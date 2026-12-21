"""Entraînement MaskablePPO d'un skill (combat pour l'instant).

Tout ce qu'un run produit va dans `<out>/<nom>/` (hors de /tmp, que WSL vide au
redémarrage) :
    config.yaml           configuration effective
    tb/                   TensorBoard (récompense, issues des combats, banc)
    checkpoints/          un modèle toutes les `checkpoint_every` décisions
    latest.zip, best.zip  dernier modèle et meilleur au banc de test
    bench.jsonl           historique du banc (appris) ; baseline_bench.json (scripté)
    interrupted.zip       modèle sauvé sur Ctrl-C

Reprise : `pokeblue train battle --resume <out>/<nom>/latest.zip` (compteur conservé).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

from pokeblue.rl.battle_env import BattleEnv, BattleEnvConfig
from pokeblue.rl.bc import BCConfig
from pokeblue.rl.bench import SCRIPTED, format_summary, run_bench


@dataclass
class BenchConfig:
    every: int = 100_000            # décisions entre deux bancs
    episodes: int = 200
    seeds: list[int] = field(default_factory=lambda: [10, 11])
    workers: int = 2
    seed: int = 0
    # Volets supplémentaires, chacun avec sa banque et ses graines de test, ex.
    # [{name: ligue, bank: data/battles/forged, seeds: [140, …], episodes: 150}].
    # Avec des volets, le meilleur modèle est celui du meilleur taux de victoire moyen.
    suites: list[dict] = field(default_factory=list)


@dataclass
class TrainConfig:
    name: str = "battle"
    out: str = "runs/battle"
    total_timesteps: int = 2_000_000
    n_envs: int = 8
    seed: int = 0
    device: str = "cpu"
    checkpoint_every: int = 100_000
    net_arch: list[int] = field(default_factory=lambda: [256, 256])
    ppo: dict = field(default_factory=dict)
    normalize_reward: bool = False   # VecNormalize (récompense seulement) : échelles variées
    env: BattleEnvConfig = field(default_factory=BattleEnvConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    bc: BCConfig = field(default_factory=BCConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        env = BattleEnvConfig.from_dict(raw.pop("env", {}))
        bench = BenchConfig(**raw.pop("bench", {}))
        bc = BCConfig(**raw.pop("bc", {}))
        return cls(**raw, env=env, bench=bench, bc=bc)

    @property
    def run_dir(self) -> Path:
        return Path(self.out) / self.name

    def test_env(self) -> BattleEnvConfig:
        return replace(self.env, seeds=self.bench.seeds)

    def bench_suites(self) -> list[tuple[str, BattleEnvConfig, int]]:
        """(nom, environnement de test, combats) : le banc principal puis les volets."""
        out = [("principal", self.test_env(), self.bench.episodes)]
        for suite in self.bench.suites:
            env = replace(self.env, bank=suite.get("bank", self.env.bank), seeds=suite["seeds"],
                          badges=suite.get("badges"))
            out.append((suite["name"], env, suite.get("episodes", self.bench.episodes)))
        return out


def _make_env(config: BattleEnvConfig, seed: int):
    def init():
        return BattleEnv(config, seed=seed)
    return init


def _callbacks(config: TrainConfig):
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

    run_dir = config.run_dir

    class OutcomeCallback(BaseCallback):
        """Issues des combats terminés (victoire, défaite, fuite) dans TensorBoard."""

        def __init__(self) -> None:
            super().__init__()
            self.outcomes: list[str] = []

        def _on_step(self) -> bool:
            for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
                if done:
                    self.outcomes.append(info.get("outcome", "truncated"))
            if len(self.outcomes) >= 100:
                for o in ("win", "loss", "escape", "truncated"):
                    self.logger.record(f"battle/{o}", self.outcomes.count(o) / len(self.outcomes))
                self.outcomes.clear()
            return True

    class BenchCallback(BaseCallback):
        """Banc sur les parties de test toutes les `bench.every` décisions ; garde le
        meilleur modèle (récompense moyenne)."""

        def __init__(self) -> None:
            super().__init__()
            self.next_at = config.bench.every
            self.best = float("-inf")

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next_at:
                return True
            self.next_at += config.bench.every
            latest = run_dir / "latest.zip"
            self.model.save(latest)
            summaries, wins = {}, []
            for name, env, episodes in config.bench_suites():
                result = run_bench(env, str(latest), episodes, config.bench.seed,
                                   config.bench.workers)
                summaries[name] = result["summary"]
                s = result["summary"]["all"]
                prefix = "bench" if name == "principal" else f"bench_{name}"
                for key in ("win", "loss", "escape", "truncated", "reward", "party_hp",
                            "items_used"):
                    self.logger.record(f"{prefix}/{key}", s[key])
                wins.append(s["win"])
                print(format_summary(f"[banc {self.num_timesteps} — {name}]", result["summary"]),
                      flush=True)
            record = {"timesteps": self.num_timesteps, "time": time.time(),
                      "summary": summaries["principal"]}
            if config.bench.suites:
                record["suites"] = summaries
            with open(run_dir / "bench.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            score = (sum(wins) / len(wins) if config.bench.suites
                     else summaries["principal"]["all"]["reward"])
            if score > self.best:
                self.best = score
                self.model.save(run_dir / "best.zip")
            return True

    every = max(config.checkpoint_every // config.n_envs, 1)
    return [CheckpointCallback(every, str(run_dir / "checkpoints"), name_prefix=config.name),
            OutcomeCallback(), BenchCallback()]


def lean_subproc_vec_env(env_fns):
    """SubprocVecEnv dont les sous-processus n'importent pas torch (vec_worker)."""
    import multiprocessing as mp

    from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv

    from pokeblue.rl.vec_worker import PickledFn, worker

    class LeanSubprocVecEnv(SubprocVecEnv):
        def __init__(self, fns) -> None:      # noqa: D107 — reprend SubprocVecEnv.__init__
            self.waiting, self.closed = False, False
            ctx = mp.get_context("forkserver")
            self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in fns], strict=True)
            self.processes = []
            for work_remote, remote, fn in zip(self.work_remotes, self.remotes, fns, strict=True):
                process = ctx.Process(target=worker, args=(work_remote, remote, PickledFn(fn)),
                                      daemon=True)
                process.start()
                self.processes.append(process)
                work_remote.close()
            self.remotes[0].send(("get_spaces", None))
            observation_space, action_space = self.remotes[0].recv()
            VecEnv.__init__(self, len(fns), observation_space, action_space)

        def env_is_wrapped(self, wrapper_class, indices=None):
            # Envoyer la classe (ex. Monitor) ferait importer SB3 au worker ; nos
            # environnements ne sont jamais enveloppés.
            return [False] * len(self._get_indices(indices))

    return LeanSubprocVecEnv(env_fns)


def train(config: TrainConfig, resume: str | None = None) -> Path:
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import VecMonitor

    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False,
                                                         allow_unicode=True), encoding="utf-8")

    baseline = run_dir / "baseline_bench.json"
    if not baseline.exists():
        print("banc de la baseline scriptée (référence)…", flush=True)
        refs = {}
        for name, env, episodes in config.bench_suites():
            ref = run_bench(env, SCRIPTED, episodes, config.bench.seed, config.bench.workers)
            refs[name] = ref["summary"]
            print(format_summary(f"[baseline scriptée — {name}]", ref["summary"]), flush=True)
        baseline.write_text(json.dumps(refs["principal"] if len(refs) == 1 else refs, indent=2),
                            encoding="utf-8")

    envs = [_make_env(config.env, config.seed * 1000 + i) for i in range(config.n_envs)]
    venv = VecMonitor(lean_subproc_vec_env(envs) if config.n_envs > 1 else _single(envs[0]))
    norm_path = run_dir / "vecnormalize.pkl"
    if config.normalize_reward:
        from stable_baselines3.common.vec_env import VecNormalize

        if resume and norm_path.exists():
            venv = VecNormalize.load(str(norm_path), venv)
        else:
            venv = VecNormalize(venv, norm_obs=False, norm_reward=True,
                                gamma=config.ppo.get("gamma", 0.99))
    try:
        if resume:
            model = MaskablePPO.load(resume, env=venv, device=config.device,
                                     tensorboard_log=str(run_dir / "tb"))
        else:
            model = MaskablePPO("MlpPolicy", venv, seed=config.seed, device=config.device,
                                tensorboard_log=str(run_dir / "tb"), verbose=1,
                                policy_kwargs={"net_arch": config.net_arch}, **config.ppo)
            if config.bc.episodes:
                _imitation(model, config)
        try:
            model.learn(config.total_timesteps, callback=_callbacks(config),
                        reset_num_timesteps=not resume, tb_log_name=config.name)
        except KeyboardInterrupt:
            model.save(run_dir / "interrupted.zip")
            print(f"interrompu : {run_dir / 'interrupted.zip'}")
            return run_dir
        model.save(run_dir / "latest.zip")
    finally:
        if config.normalize_reward:
            venv.save(str(norm_path))
        venv.close()
    return run_dir


def _imitation(model, config: TrainConfig) -> None:
    from pokeblue.rl.bc import (
        collect_demos,
        collect_demos_with_returns,
        pretrain,
        pretrain_with_value,
    )

    print(f"imitation de la baseline : {config.bc.episodes} combats…", flush=True)
    if config.bc.value:
        gamma = config.ppo.get("gamma", 0.99)
        obs, masks, actions, returns = collect_demos_with_returns(config.env, config.bc, gamma)
        stats = pretrain_with_value(model, obs, masks, actions, returns, config.bc,
                                    config.normalize_reward)
        detail = f"variance de la valeur expliquée {stats['value_explained_variance']:.2f}"
    else:
        obs, masks, actions = collect_demos(config.env, config.bc)
        stats = pretrain(model, obs, masks, actions, config.bc)
        detail = f"perte {stats['loss']:.3f}"
    (config.run_dir / "bc.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"imitation : {stats['samples']} décisions, précision {stats['accuracy']:.1%}, "
          f"{detail}", flush=True)


def _single(init):
    from stable_baselines3.common.vec_env import DummyVecEnv

    return DummyVecEnv([init])
