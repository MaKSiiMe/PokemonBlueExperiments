"""Imitation supervisée de l'élève (GPU si disponible).

Données : les parties réussies du professeur (`record`). On sépare entraînement et
validation **par partie** : une partie de validation n'a jamais été vue, ce qui mesure
la généralisation et pas l'apprentissage par cœur. Le meilleur modèle (perte de
validation) est gardé dans `<out>/model.pt`, l'historique dans `metrics.json`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from pokeblue.state.mode_detector import Mode
from pokeblue.student.obs import BUTTONS, MODES, N_ACTIONS, NOOP, V2_SIZE, VEC_SIZE

ACTION_NAMES = (*BUTTONS, "noop")
# Colonnes de `vec` (obs.encode) : x, y, 4 orientations, puis le mode et l'état scripté.
OVERWORLD_COLUMN = 6 + MODES.index(Mode.OVERWORLD)
SCRIPTED_COLUMN = 6 + len(MODES)


@dataclass
class StudentTrainConfig:
    data: list[str] = field(default_factory=lambda: ["data/student/brock"])
    train_seeds: list[int] = field(default_factory=lambda: list(range(0, 32)))
    val_seeds: list[int] = field(default_factory=lambda: list(range(32, 40)))
    out: str = "runs/student/brock-bc"
    epochs: int = 10
    batch_size: int = 1024
    learning_rate: float = 3e-4      # au début, puis décroissance en cosinus jusqu'à 0
    weight_decay: float = 1e-4
    device: str = "cuda"
    only_success: bool = True
    init: str | None = None           # reprendre un modèle (DAgger)
    files_per_chunk: int = 12         # parties chargées à la fois (mémoire vive bornée)
    old_obs: bool = False             # témoin : observation d'avant obs.FULL, mêmes données


def episode_files(dirs: list[str], seeds: list[int], only_success: bool = True) -> list[Path]:
    """Enregistrements retenus. Les parties DAgger (étiquettes du professeur sur les
    états de l'élève) sont gardées même si l'élève n'a pas atteint le jalon."""
    files = []
    for d in dirs:
        for seed in seeds:
            for npz in sorted(Path(d).glob(f"seed_{seed:03d}*.npz")):
                meta = json.loads(npz.with_suffix(".json").read_text(encoding="utf-8"))
                dagger = meta.get("student_actions", 0) > 0
                if only_success and not meta.get("success", True) and not dagger:
                    continue
                files.append(npz)
    return files


def usable(npz: Path, data: dict[str, np.ndarray]) -> np.ndarray:
    """Exemples à apprendre. Les marches au hasard du professeur sont écartées. Dans les
    parties DAgger d'avant le 21/12 au soir, le professeur ignorait le bouton joué et
    répondait « attendre » au milieu d'un chemin (jusqu'à 21 % des états libres, 2 %
    normalement) : on y écarte ces étiquettes."""
    if "valid" in data:
        return data["valid"]
    meta = json.loads(npz.with_suffix(".json").read_text(encoding="utf-8"))
    keep = np.ones(len(data["labels"]), dtype=bool)
    if meta.get("student_actions", 0) > 0:
        free = (data["vecs"][:, OVERWORLD_COLUMN] == 1) & (data["vecs"][:, SCRIPTED_COLUMN] == 0)
        keep &= ~(free & (data["labels"] == NOOP))
    return keep


def load_files(files: list[Path]) -> dict[str, np.ndarray]:
    parts: dict[str, list] = {"tiles": [], "maps": [], "vecs": [], "labels": []}
    for npz in files:
        data = dict(np.load(npz))
        keep = usable(npz, data)
        for k in parts:
            parts[k].append(data[k][keep])
    if not parts["labels"]:
        raise ValueError("aucun enregistrement")
    return {k: np.concatenate(v) for k, v in parts.items()}


def load(dirs: list[str], seeds: list[int], only_success: bool = True) -> dict[str, np.ndarray]:
    files = episode_files(dirs, seeds, only_success)
    if not files:
        raise ValueError(f"aucune donnée dans {dirs} pour les graines {seeds}")
    return load_files(files)


def iter_chunks(files: list[Path], rng: np.random.Generator, files_per_chunk: int):
    """Les parties mélangées, chargées `files_per_chunk` à la fois : la mémoire ne
    dépend plus de la quantité totale de données (3,6 M d'exemples = 6,6 Go, au-delà
    de la RAM de WSL)."""
    order = [files[i] for i in rng.permutation(len(files))]
    for start in range(0, len(order), files_per_chunk):
        yield load_files(order[start:start + files_per_chunk])


def _batches(n: int, size: int, rng: np.random.Generator | None):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for start in range(0, n, size):
        yield order[start:start + size]


def evaluate(model, data: dict, device: str, batch: int = 4096) -> dict:
    import torch as th

    model.eval()
    losses, correct = [], np.zeros(N_ACTIONS)
    totals = np.bincount(data["labels"], minlength=N_ACTIONS).astype(float)
    with th.no_grad():
        for idx in _batches(len(data["labels"]), batch, None):
            t, m, v, y = (th.as_tensor(data[k][idx], device=device)
                          for k in ("tiles", "maps", "vecs", "labels"))
            logits, _ = model(t, m, v)
            losses.append(float(th.nn.functional.cross_entropy(logits, y.long(), reduction="sum")))
            pred = logits.argmax(1).cpu().numpy()
            yy = data["labels"][idx]
            for a in range(N_ACTIONS):
                correct[a] += int(((pred == a) & (yy == a)).sum())
    model.train()
    return {"loss": sum(losses) / len(data["labels"]),
            "accuracy": float(correct.sum() / totals.sum()),
            "per_action": {ACTION_NAMES[a]: round(correct[a] / totals[a], 3) if totals[a] else None
                           for a in range(N_ACTIONS)}}


# Couches dont l'entrée grandit avec l'observation (dimension 1 des poids).
GROWING = ("state.0.weight", "conv.0.weight", "trunk.0.weight")


def extend(weights: dict, model) -> dict:
    """Poids d'un modèle à l'observation plus courte, adaptés à `model` : les nouvelles
    entrées partent d'un poids nul (elles sont toujours ajoutées à la fin), le modèle joue
    donc exactement comme avant tant qu'il n'a pas appris à s'en servir."""
    import torch as th

    target = model.state_dict()
    out = target | weights                                  # nouveaux plongements : ceux de `model`
    for name in GROWING:
        old = weights[name]
        missing = target[name].shape[1] - old.shape[1]
        if missing > 0:
            out[name] = th.cat([old, old.new_zeros(old.shape[0], missing, *old.shape[2:])], dim=1)
    return out


def train(config: StudentTrainConfig) -> Path:
    import torch as th

    from pokeblue.student.model import StudentNet

    device = config.device if th.cuda.is_available() or config.device == "cpu" else "cpu"
    out = Path(config.out)
    out.mkdir(parents=True, exist_ok=True)
    train_files = episode_files(config.data, config.train_seeds, config.only_success)
    if not train_files:
        raise ValueError(f"aucune donnée d'entraînement dans {config.data}")
    val_data = load(config.data, config.val_seeds, config.only_success)
    print(f"imitation : {len(train_files)} parties d'entraînement (lues par morceaux de "
          f"{config.files_per_chunk}), {len(val_data['labels'])} exemples de validation "
          f"({device})", flush=True)
    model = StudentNet(vec_size=V2_SIZE if config.old_obs else VEC_SIZE).to(device)
    if config.init:
        model.load_state_dict(extend(th.load(config.init, map_location=device), model))
    optimizer = th.optim.AdamW(model.parameters(), lr=config.learning_rate,
                               weight_decay=config.weight_decay)
    rng = np.random.default_rng(0)
    history, best = [], float("inf")
    for epoch in range(config.epochs):
        t0 = time.perf_counter()
        seen, train_probe = 0, None
        chunks = -(-len(train_files) // config.files_per_chunk)
        for c, chunk in enumerate(iter_chunks(train_files, rng, config.files_per_chunk)):
            # Les parties arrivent par morceaux : à pas constant, le modèle gardé dépend des
            # dernières lues (perte de validation en dents de scie, 26/12).
            progress = (epoch + c / chunks) / config.epochs
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * (1 + math.cos(math.pi * progress)) / 2
            if train_probe is None:
                train_probe = {k: v[:50_000] for k, v in chunk.items()}
            for idx in _batches(len(chunk["labels"]), config.batch_size, rng):
                t, m, v, y = (th.as_tensor(chunk[k][idx], device=device)
                              for k in ("tiles", "maps", "vecs", "labels"))
                logits, _ = model(t, m, v)
                loss = th.nn.functional.cross_entropy(logits, y.long())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            seen += len(chunk["labels"])
            del chunk
        val = evaluate(model, val_data, device)
        tr = evaluate(model, train_probe, device)
        history.append({"epoch": epoch + 1, "train": tr, "val": val, "examples": seen,
                        "time": round(time.perf_counter() - t0, 1)})
        print(f"époque {epoch + 1} : {seen} exemples, précision entraînement {tr['accuracy']:.1%}, "
              f"validation {val['accuracy']:.1%} (perte {val['loss']:.3f})", flush=True)
        if val["loss"] < best:
            best = val["loss"]
            th.save(model.state_dict(), out / "model.pt")
    (out / "metrics.json").write_text(json.dumps({"config": asdict(config), "history": history},
                                                 indent=2), encoding="utf-8")
    return out / "model.pt"
