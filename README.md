# Pokémon Blue AI

An AI that plays Pokémon Blue (Game Boy, 1996) from a new game, built in two parts:

- **a scripted teacher** that reads the game state, plans its route and **beats the Champion**;
- **a learned student**, a single neural network that watches the teacher and has to play on its own.

| | Where it stands (December 2026) |
| :--- | :--- |
| **Teacher** | Beats the Champion in **18 of 18** games from a new game, 6 with each starter, in 43,750 actions (median) |
| **Student** | Reaches the 3rd badge (Lt. Surge) in **57 of 64** games on unseen seeds, with no script behind it |
| **Next** | Relabel the student's games with the new teacher, then train it past the 3rd badge |

---

## How it works

### The teacher: one button at a time

![The game is read as a GameState, the orchestrator asks the strategy for a goal, gives it to a skill (navigation, battle or menus), and presses the button the skill returns](docs/diagrams/agent.svg)

Every action, the game is read again (RAM and screen tiles), then one button is held for 24 frames (0.4 s).

- **Strategy** picks the next goal: heal, buy, teach a move, train, or head for the next story milestone.
- **Navigation** finds the shortest path over the game's 222 maps, including doors, ledges, boulders, Cut and Surf. It rides the bicycle, flies between towns and uses Repels when the trip is long enough.
- **Battle** scores each move with the Gen 1 formulas (type, power, accuracy, stats), heals before a knockout, and switches or catches when it helps.
- **Knowledge** (maps, types, shops, trainers) is generated from the [pokered](https://github.com/pret/pokered) disassembly, never typed by hand.

Details: [docs/baseline.md](docs/baseline.md), [docs/state.md](docs/state.md), [docs/knowledge.md](docs/knowledge.md).

### The student: learning by watching

![The teacher's successful games are recorded, the student imitates them, plays alone on unseen seeds, and the teacher labels the student's own games to correct it](docs/diagrams/student.svg)

The student is one network of about 1.4 M parameters. It sees the screen tiles, the characters around it, the map and what a player can read in the menus. It gets **no goal and no path from the script**: it has to work out where to go.

Imitation alone drifts as soon as the student makes a mistake the teacher never made. With **DAgger**, the student plays and the teacher says what it would have pressed, so those situations end up in the training data.

| Student playing alone, 64 unseen seeds | Brock | Misty | Cut | Lt. Surge |
| :--- | :---: | :---: | :---: | :---: |
| Previous best (`surge-dag3`) | 56 | 55 | 23 | 20 |
| **Current best (`full-dag1`)** | **63** | **62** | **58** | **57** |

Battles were also trained with reinforcement learning (MaskablePPO on real emulator battles). It matched the script in the early game but did not clearly beat it, and it did not solve the Elite Four. Full results, including what failed: [docs/training.md](docs/training.md).

---

## Progress of the teacher

![Median actions to reach each milestone for three versions of the teacher](docs/diagrams/teacher_history.svg)

| Version of the teacher | Games | Brock | Erika | 8th badge | Champion | Games won |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| Oct 2, first version (stops at 2 badges) | 8 | 8,300 | — | — | — | 0/8 |
| Oct 2, October version (stops at 4 badges) | 8 | 8,000 | 33,605 | — | — | 0/8 |
| Dec 27, full route, first try | 10 | 8,645 | 33,620 | 62,160 | 82,560 | 3/10 |
| Dec 27, on foot | 10 | 8,415 | 33,195 | 58,630 | 71,875 | 10/10 |
| Dec 27, bicycle, Fly, Repels, bulk buying | 9 | 6,700 | 26,340 | 42,500 | 52,720 | 9/9 |
| Dec 27, speedrun tips | 18 | 5,510 | 22,665 | 37,900 | 44,960 | 18/18 |
| **Dec 27, road trainers, PP before leaders** | 18 | 4,190 | 22,635 | 36,190 | 43,750 | 18/18 |

Median actions among the games that reach each milestone. The latest version needs **39 % fewer actions** than the one on foot. It borrows from speedrunners: a Poké Doll replaces the whole Rocket Hideout, Brock is fought at a lower level, and useful TMs are picked up on the way. The last step barely changes the median (−3 %, within noise) but removes the very slow games: beating Brock now takes 6,140 actions at worst instead of 14,480. The last three versions play the three starters in turn; earlier ones only played Bulbasaur. An action lasts 0.4 s, so a full game is about 5 hours of game time.

The chart is drawn by `scripts/plot_teacher_history.py` from the evaluation reports.

---

## Quick start

Requirements: Python 3.12 and a legally obtained Pokémon Blue ROM at `ROMs/PokemonBlue.gb` (**not distributed with this repository**).

```bash
git clone https://github.com/MaKSiiMe/PokemonBlueExperiments.git
cd PokemonBlueExperiments
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                    # ROM-dependent tests are skipped without the ROM
```

Watch the teacher play, or measure it:

```bash
pokeblue run --seed 0                     # one game from the new-game savestate
pokeblue eval --runs 9 --workers 9        # 9 games, 3 per starter → logs/eval/<date>/report.md
pokeblue run --start-state logs/eval/<run>/seed_000/failures/<step>_<skill>.state   # replay a failure
```

Train and test the student:

```bash
pokeblue student-record --stop-at beat_lt_surge          # teacher games
pokeblue student-train --data data/student/<games> --out runs/student/<name>
pokeblue student-eval --model runs/student/<name>/model.pt
```

Follow the results:

```bash
pokeblue dashboard                        # progress curves and the 507 game events (mandatory ones highlighted), one HTML page
pokeblue visuals --model runs/student/<name>/model.pt    # teacher and student side by side
pokeblue track                            # runs, evaluations and models to MLflow (MLFLOW_TRACKING_URI)
BACKUP_DEST=<host>:<folder> scripts/backup.sh   # games, models and evaluations to another machine
```

Generated data can be rebuilt from pinned pokered commits: `scripts/gen_ram_symbols.py`, `scripts/gen_gen1_data.py` and `pokeblue build-knowledge`. The list of mandatory events comes from `scripts/gen_mandatory_events.py`, which also needs a recorded teacher game.

---

## Repository

```
src/pokeblue/
├── emulator/       PyBoy wrapper, button timings
├── state/          GameState, screen reading, mode detection, RAM symbols (generated)
├── knowledge/      maps, types, trainers (generated), route and milestones (YAML)
├── skills/         navigation, battle, menus, dialogs, puzzles
├── orchestrator/   strategy, main loop, game runner
├── eval/           N games → report
├── rl/             battle environment, PPO training, forged late-game battles
├── student/        observation, network, recording, imitation, evaluation
└── tools/          the `pokeblue` commands
configs/            evaluation and training settings
docs/               one page per layer, plus docs/diagrams
tests/              rules, skills, navigation, regressions found in play
```

The first version of the project (an end-to-end PPO agent on pixels, aiming for the first badge) is archived in [docs/archive/first-version.md](docs/archive/first-version.md). Its code is still in `src/agent`, `src/emulator` and `run_agent.py`.

**Built with** [PyBoy](https://github.com/Baekalfen/PyBoy), [PyTorch](https://pytorch.org/), [Stable Baselines3](https://stable-baselines3.readthedocs.io/) and [sb3-contrib](https://sb3-contrib.readthedocs.io/). Game data from [pret/pokered](https://github.com/pret/pokered). Diagrams drawn with [Archify](https://github.com/tt-a1i/archify).

---

## Author

**Maxime** — Machine Learning specialization @ Holberton School

[![GitHub](https://img.shields.io/badge/GitHub-MaKSiiMe-blue?style=flat&logo=github)](https://github.com/MaKSiiMe)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Maxime-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/maxime-truel/)
