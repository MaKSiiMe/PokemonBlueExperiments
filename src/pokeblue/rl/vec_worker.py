"""Worker d'environnement sans torch, pour `LeanSubprocVecEnv` (pokeblue.rl.train).

Le worker de SubprocVecEnv vit dans stable_baselines3 : le dépiler dans un
sous-processus importe SB3 donc torch, soit ~500 Mo par instance PyBoy (650 Mo au
lieu de ~150). Celui-ci parle le même protocole (commandes step, reset, close,
get_spaces, env_method, get_attr, has_attr, set_attr) sans rien importer de SB3 ;
ce module ne doit donc jamais importer torch ni stable_baselines3.
"""

from __future__ import annotations

import cloudpickle


class PickledFn:
    """Fabrique d'environnement sérialisée avec cloudpickle (fermetures comprises)."""

    def __init__(self, fn) -> None:
        self.fn = fn

    def __getstate__(self):
        return cloudpickle.dumps(self.fn)

    def __setstate__(self, data) -> None:
        self.fn = cloudpickle.loads(data)


def worker(remote, parent_remote, env_fn: PickledFn) -> None:
    parent_remote.close()
    env = env_fn.fn()
    reset_info: dict = {}
    while True:
        try:
            cmd, data = remote.recv()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd == "step":
            obs, reward, terminated, truncated, info = env.step(data)
            done = terminated or truncated
            info["TimeLimit.truncated"] = truncated and not terminated
            if done:
                info["terminal_observation"] = obs
                obs, reset_info = env.reset()
            remote.send((obs, reward, done, info, reset_info))
        elif cmd == "reset":
            options = {"options": data[1]} if data[1] else {}
            obs, reset_info = env.reset(seed=data[0], **options)
            remote.send((obs, reset_info))
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.action_space))
        elif cmd == "env_method":
            remote.send(env.get_wrapper_attr(data[0])(*data[1], **data[2]))
        elif cmd == "get_attr":
            remote.send(env.get_wrapper_attr(data))
        elif cmd == "has_attr":
            try:
                env.get_wrapper_attr(data)
                remote.send(True)
            except AttributeError:
                remote.send(False)
        elif cmd == "set_attr":
            setattr(env, data[0], data[1])
            remote.send(None)
        else:
            raise NotImplementedError(f"commande inconnue du worker : {cmd}")
