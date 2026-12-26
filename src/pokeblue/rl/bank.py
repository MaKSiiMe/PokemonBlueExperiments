"""Banque de départs : savestates enregistrés pendant les parties de la baseline.

`pokeblue collect-battles` joue N parties avec `RunConfig.battle_bank_dir` et range
chaque début de combat dans `<banque>/seed_XXX/` (savestate gzip + `index.jsonl`).
La séparation entraînement / test se fait par graine de partie : un combat de test
vient d'une partie dont aucun combat n'a servi à l'entraînement.
"""

from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BankEntry:
    path: Path
    seed: int
    step: int
    map: str
    kind: str                 # "wild" ou "trainer"
    badges: int
    milestone: str | None
    party: tuple[tuple[str, int], ...]

    def load(self) -> bytes:
        return gzip.decompress(self.path.read_bytes())


class BattleBank:
    def __init__(self, entries: list[BankEntry]) -> None:
        if not entries:
            raise ValueError("banque de départs vide")
        self.entries = entries
        self._weights: list[float] | None = None
        self._weights_key: tuple | None = None

    @classmethod
    def load(cls, root: str | Path | list, seeds: list[int] | None = None,
             kinds: tuple[str, ...] = ("wild", "trainer"),
             badges: list[int] | None = None) -> BattleBank:
        """Toutes les entrées de `root/seed_*/index.jsonl` (une ou plusieurs banques),
        filtrées par graine, type et nombre de badges au début du combat (ex. [0] :
        avant Pierre). Les graines doivent être distinctes d'une banque à l'autre."""
        roots = [Path(r) for r in root] if isinstance(root, list | tuple) else [Path(root)]
        entries = []
        for index in sorted(i for r in roots for i in r.glob("seed_*/index.jsonl")):
            for line in index.read_text(encoding="utf-8").splitlines():
                raw = json.loads(line)
                if seeds is not None and raw["seed"] not in seeds:
                    continue
                if raw["kind"] not in kinds:
                    continue
                if badges is not None and raw["badges"] not in badges:
                    continue
                entries.append(BankEntry(
                    path=index.parent / raw["file"], seed=raw["seed"], step=raw["step"],
                    map=raw["map"], kind=raw["kind"], badges=raw["badges"],
                    milestone=raw["milestone"],
                    party=tuple((str(name), level) for name, level in raw["party"]),
                ))
        if not entries:
            raise ValueError(f"aucun départ dans {roots} (graines {seeds}, types {kinds}, "
                             f"badges {badges})")
        return cls(entries)

    def __len__(self) -> int:
        return len(self.entries)

    def sample(self, rng: random.Random, trainer_weight: float = 1.0,
               milestone_weights: dict[str, float] | None = None) -> BankEntry:
        """Tirage d'un départ ; `trainer_weight` > 1 sur-représente les dresseurs
        (plus rares que les sauvages, et décisifs pour la progression) ;
        `milestone_weights` multiplie le poids des départs dont le jalon commence par
        une clé (ex. {"forged": 8} : fin de jeu forgée, peu nombreuse)."""
        if trainer_weight == 1.0 and not milestone_weights:
            return rng.choice(self.entries)
        if self._weights is None or self._weights_key != (trainer_weight, str(milestone_weights)):
            self._weights_key = (trainer_weight, str(milestone_weights))
            self._weights = [self._weight(e, trainer_weight, milestone_weights or {})
                             for e in self.entries]
        return rng.choices(self.entries, weights=self._weights, k=1)[0]

    @staticmethod
    def _weight(e: BankEntry, trainer_weight: float, milestone_weights: dict) -> float:
        w = trainer_weight if e.kind == "trainer" else 1.0
        for prefix, factor in milestone_weights.items():
            if (e.milestone or "").startswith(prefix):
                w *= factor
        return w

    def summary(self) -> dict:
        kinds: dict[str, int] = {}
        for e in self.entries:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        return {"entries": len(self.entries), "kinds": kinds,
                "seeds": sorted({e.seed for e in self.entries}),
                "badges": sorted({e.badges for e in self.entries})}
