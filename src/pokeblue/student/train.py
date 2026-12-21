"""Imitation supervisée de l'élève (GPU si disponible).

Données : les parties réussies du professeur (`record`). On sépare entraînement et
validation **par partie** : une partie de validation n'a jamais été vue, ce qui mesure
la généralisation et pas l'apprentissage par cœur. Le meilleur modèle (perte de
validation) est gardé dans `<out>/model.pt`, l'historique dans `metrics.json`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from pokeblue.student.obs import BUTTONS, N_ACTIONS

ACTION_NAMES = (*BUTTONS, "noop")


@dataclass
class StudentTrainConfig:
    data: list[str] = field(default_factory=lambda: ["data/student/brock"])
    train_seeds: list[int] = field(default_factory=lambda: list(range(0, 32)))
    val_seeds: list[int] = field(default_factory=lambda: list(range(32, 40)))
    out: str = "runs/student/brock-bc"
    epochs: int = 10
    batch_size: int = 1024
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    device: str = "cuda"
    only_success: bool = True
    init: str | None = None           # reprendre un modèle (DAgger)
    memory: bool = False              # mémoire courte (student.memory) ajoutée au vecteur


def load(dirs: list[str], seeds: list[int], only_success: bool = True,
         memory: bool = False) -> dict[str, np.ndarray]:
    parts: dict[str, list] = {"tiles": [], "maps": [], "vecs": [], "labels": []}
    for d in dirs:
        for seed in seeds:
            for npz in sorted(Path(d).glob(f"seed_{seed:03d}*.npz")):
                meta = json.loads(npz.with_suffix(".json").read_text(encoding="utf-8"))
                # Parties DAgger : étiquettes du professeur sur les états de l'élève, utiles
                # même si l'élève n'a pas atteint le jalon.
                dagger = meta.get("student_actions", 0) > 0
                if only_success and not meta.get("success", True) and not dagger:
                    continue
                data = dict(np.load(npz))
                if memory:
                    from pokeblue.student.memory import memory_for_episode

                    mem = memory_for_episode(data["maps"], data["vecs"].astype(np.float32))
                    data["vecs"] = np.concatenate([data["vecs"], mem.astype(np.float16)], axis=1)
                for k in parts:
                    parts[k].append(data[k])
    if not parts["labels"]:
        raise ValueError(f"aucune donnée dans {dirs} pour les graines {seeds}")
    return {k: np.concatenate(v) for k, v in parts.items()}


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


def train(config: StudentTrainConfig) -> Path:
    import torch as th

    from pokeblue.student.model import StudentNet

    device = config.device if th.cuda.is_available() or config.device == "cpu" else "cpu"
    out = Path(config.out)
    out.mkdir(parents=True, exist_ok=True)
    train_data = load(config.data, config.train_seeds, config.only_success, config.memory)
    val_data = load(config.data, config.val_seeds, config.only_success, config.memory)
    print(f"imitation : {len(train_data['labels'])} exemples d'entraînement, "
          f"{len(val_data['labels'])} de validation ({device})", flush=True)
    model = StudentNet(vec_size=train_data["vecs"].shape[1]).to(device)
    if config.init:
        state = th.load(config.init, map_location=device)
        if state["state.0.weight"].shape[1] == model.vec_size:
            model.load_state_dict(state)
        else:
            print("modèle de départ ignoré : taille d'observation différente (mémoire)", flush=True)
    optimizer = th.optim.AdamW(model.parameters(), lr=config.learning_rate,
                               weight_decay=config.weight_decay)
    rng = np.random.default_rng(0)
    history, best = [], float("inf")
    for epoch in range(config.epochs):
        t0 = time.perf_counter()
        for idx in _batches(len(train_data["labels"]), config.batch_size, rng):
            t, m, v, y = (th.as_tensor(train_data[k][idx], device=device)
                          for k in ("tiles", "maps", "vecs", "labels"))
            logits, _ = model(t, m, v)
            loss = th.nn.functional.cross_entropy(logits, y.long())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val = evaluate(model, val_data, device)
        tr = evaluate(model, {k: v[:50_000] for k, v in train_data.items()}, device)
        history.append({"epoch": epoch + 1, "train": tr, "val": val,
                        "time": round(time.perf_counter() - t0, 1)})
        print(f"époque {epoch + 1} : précision entraînement {tr['accuracy']:.1%}, "
              f"validation {val['accuracy']:.1%} (perte {val['loss']:.3f})", flush=True)
        if val["loss"] < best:
            best = val["loss"]
            th.save(model.state_dict(), out / "model.pt")
    (out / "metrics.json").write_text(json.dumps({"config": asdict(config), "history": history},
                                                 indent=2), encoding="utf-8")
    return out / "model.pt"
