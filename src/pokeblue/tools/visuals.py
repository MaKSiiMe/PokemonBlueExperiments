"""`pokeblue visuals` : le professeur et l'élève, comparés en images.

    pokeblue visuals --model runs/student/misty-dag4/model.pt --seeds 700,704,705,706

Dans `figures/<modèle>/` (joint au run MLflow par `pokeblue track`) :
- `video.mp4`       : même graine, le professeur à gauche, l'élève à droite, au même
                      nombre d'actions, en accéléré ;
- `trajets.png`     : cases visitées dehors par chacun, sur la carte du jeu ;
- `progression.png` : part des parties qui atteignent chaque jalon, par modèle ;
- `rythme.png`      : actions jusqu'à chaque jalon, professeur et élève.

Les images viennent de l'écran du jeu : `figures/` n'est pas versionné.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import statistics
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pokeblue.tools.forge_battles import parse_seeds
from pokeblue.tools.track import seed_evaluations

FRAME_EVERY = 10            # une image toutes les 10 actions (24 frames chacune)
FPS = 30
SCALE = 3
# Palette de référence validée : bleu = professeur, orange = élève (toujours).
TEACHER, STUDENT = "#257de0", "#f47230"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
LABELS = {"get_starter": "Starter", "rival_oaks_lab": "Rival (labo)", "get_oaks_parcel": "Colis",
          "get_pokedex": "Pokédex", "beat_brock": "Pierre", "cross_mt_moon": "Mont Sélénite",
          "beat_cerulean_rival": "Rival (Azuria)", "beat_misty": "Ondine",
          "get_ss_ticket": "Passe Bateau", "beat_cerulean_rocket": "Rocket (Azuria)",
          "ss_anne_rival": "Rival (Océane)", "get_hm01_cut": "CS01 Coupe",
          "beat_lt_surge": "Major Bob"}


# ── Capture d'une partie ──────────────────────────────────────────────────────

def capture(args) -> dict:
    """Une partie sans bruit, du professeur (`model` None) ou de l'élève."""
    model, seed, stop_at, max_steps, frames = args
    from pokeblue.emulator.core import TICKS_PER_ACTION, Emulator
    from pokeblue.knowledge.gen1_data import MAPS
    from pokeblue.knowledge.navigation import Progress
    from pokeblue.knowledge.progression import completed
    from pokeblue.orchestrator.core import Orchestrator
    from pokeblue.orchestrator.strategy import Strategy
    from pokeblue.state.game_state import GameState
    from pokeblue.student.obs import BUTTONS, NOOP
    from pokeblue.student.play import StudentPolicy

    rng = random.Random(seed)
    images, status, path, milestones = [], [], [], {}
    student = StudentPolicy(model, 1.0, seed) if model else None
    orch = None if model else Orchestrator(Strategy(), seed=seed)
    with Emulator("ROMs/PokemonBlue.gb") as emu:
        emu.load_state("states/PokemonBlue.gb.state")
        emu.tick(rng.randrange(601))
        prev, step = NOOP, 0
        for step in range(max_steps):
            s = GameState.from_memory(emu.snapshot())
            path.append((s.map_id, s.x, s.y))
            if step % 10 == 0:
                for m in completed(Progress.from_state(s)):
                    milestones.setdefault(m.id, step)
            shot = frames and step % FRAME_EVERY == FRAME_EVERY - 1
            if student:
                prev = student.act(s, prev)
                button = None if prev == NOOP else BUTTONS[prev]
            else:
                button = orch.step(s)
            if button:
                emu.act(button, render=shot)
            else:
                emu.tick(TICKS_PER_ACTION, render=shot)
            if shot:
                images.append(np.asarray(emu.pyboy.screen.image.convert("L")).copy())
                status.append((step, MAPS[s.map_id].name if s.map_id in MAPS else "?",
                               s.party[0].level if s.party else 0, s.n_badges))
            if stop_at in milestones and step > milestones[stop_at] + 40:
                break
    return {"seed": seed, "student": bool(model), "milestones": milestones, "steps": step,
            "images": images, "status": status, "path": np.asarray(path, np.int16)}


# ── Vidéo ─────────────────────────────────────────────────────────────────────

def _font(size: int, bold: bool = False):
    from matplotlib import font_manager
    from PIL import ImageFont

    path = font_manager.findfont(font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def video(teacher: dict, student: dict, stop_at: str, out: Path) -> None:
    from PIL import Image, ImageDraw

    pad, top, bottom = 24, 64, 132
    w, h = 160 * SCALE, 144 * SCALE
    width, height = 2 * w + 3 * pad, top + h + bottom
    title, text, small = _font(24, True), _font(18), _font(15)
    order = [m for m in LABELS if m in teacher["milestones"] or m in student["milestones"]]
    total = max(len(teacher["images"]), len(student["images"])) + 2 * FPS
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(out)], stdin=subprocess.PIPE)
    speed = FRAME_EVERY * 24 * FPS // 60
    for i in range(total):
        frame = Image.new("RGB", (width, height), SURFACE)
        draw = ImageDraw.Draw(frame)
        for k, (game, name, color) in enumerate(((teacher, "Professeur (script)", TEACHER),
                                                 (student, "Élève (modèle seul)", STUDENT))):
            x = pad + k * (w + pad)
            j = min(i, len(game["images"]) - 1)
            step, place, level, badges = game["status"][j]
            draw.rectangle((x, 26, x + 14, 40), fill=color)
            draw.text((x + 24, 18), name, font=title, fill=INK)
            screen = Image.fromarray(game["images"][j]).resize((w, h), Image.NEAREST)
            frame.paste(screen.convert("RGB"), (x, top))
            y = top + h + 10
            draw.text((x, y), f"{step + 1:,} actions".replace(",", " "), font=text, fill=INK)
            draw.text((x + w, y), f"niv. {level}   badges {badges}", font=text, fill=INK, anchor="ra")
            draw.text((x, y + 26), place.replace("_", " ").title(), font=small, fill=MUTED)
            cell = w / len(order)
            for n, m in enumerate(order):
                reached = m in game["milestones"] and game["milestones"][m] <= step
                x0 = x + n * cell
                draw.rectangle((x0, y + 54, x0 + cell - 3, y + 62), fill=color if reached else GRID)
            last = [m for m in order if game["milestones"].get(m, 1 << 30) <= step]
            done = stop_at in last
            note = (f"{LABELS[stop_at]} : objectif atteint à l'action "
                    f"{game['milestones'][stop_at]}" if done
                    else f"Dernier jalon : {LABELS[last[-1]]}" if last else "Début de partie")
            draw.text((x, y + 72), note, font=small, fill=INK if done else MUTED)
            if done and j == len(game["images"]) - 1:
                draw.rectangle((x, top, x + w - 1, top + h - 1), outline=color, width=5)
        draw.text((width - pad, 8), f"graine {teacher['seed']} · ×{speed}", font=small, fill=MUTED,
                  anchor="ra")
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("ffmpeg a échoué")


# ── Carte des trajets ─────────────────────────────────────────────────────────

def world_layout(start: str = "PALLET_TOWN") -> dict[str, tuple[int, int]]:
    """Origine (en cases) de chaque carte extérieure, posées par leurs connexions."""
    from pokeblue.knowledge.maps import load_map

    origin, queue = {start: (0, 0)}, [start]
    for name in queue:
        data, (x, y) = load_map(name), origin[name]
        for c in data.connections:
            if c.map in origin:
                continue
            other = load_map(c.map)
            origin[c.map] = {"north": (x + 2 * c.offset, y - other.square_height),
                             "south": (x + 2 * c.offset, y + data.square_height),
                             "west": (x - other.square_width, y + 2 * c.offset),
                             "east": (x + data.square_width, y + 2 * c.offset)}[c.direction]
            queue.append(c.map)
    return origin


def routes_figure(teachers: list[dict], students: list[dict], name: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap

    from pokeblue.knowledge.gen1_data import MAPS
    from pokeblue.knowledge.maps import load_map, world_rules

    layout = world_layout()
    rules = world_rules()["tilesets"]
    seen = {MAPS[m].name for g in teachers + students for m in np.unique(g["path"][:, 0])
            if m in MAPS and MAPS[m].name in layout}
    x0 = min(layout[m][0] for m in seen) - 2
    y0 = min(layout[m][1] for m in seen) - 2
    x1 = max(layout[m][0] + load_map(m).square_width for m in seen) + 2
    y1 = max(layout[m][1] + load_map(m).square_height for m in seen) + 2
    ground = np.zeros((y1 - y0, x1 - x0))
    for m in seen:
        data, (ox, oy) = load_map(m), layout[m]
        passable = set(rules[data.tileset]["passable"])
        for y, row in enumerate(data.tiles):
            for x, tile in enumerate(row):
                ground[oy - y0 + y, ox - x0 + x] = 1 if tile in passable else 2

    def share(games: list[dict]) -> np.ndarray:
        """Part des parties passées par chaque case."""
        total = np.zeros_like(ground)
        for g in games:
            hit = np.zeros_like(ground, dtype=bool)
            for m, x, y in np.unique(g["path"], axis=0):
                place = MAPS[m].name if m in MAPS else None
                if place in seen:
                    cy, cx = layout[place][1] - y0 + y, layout[place][0] - x0 + x
                    if 0 <= cy < hit.shape[0] and 0 <= cx < hit.shape[1]:
                        hit[cy, cx] = True
            total += hit
        return total / len(games)

    panels = [(share(teachers), "Professeur (script)", TEACHER, len(teachers)),
              (share(students), f"Élève ({name})", STUDENT, len(students))]
    wide = ground.shape[1] > 1.3 * ground.shape[0]
    fig, axes = plt.subplots(2 if wide else 1, 1 if wide else 2, figsize=(12, 13 if wide else 9),
                             facecolor=SURFACE)
    base = ListedColormap([SURFACE, "#f2f2f2", "#d9d9d9"])
    for ax, (density, title, color, n) in zip(axes, panels, strict=True):
        ax.imshow(ground, cmap=base, vmin=0, vmax=2, interpolation="nearest")
        ramp = LinearSegmentedColormap.from_list("r", ["#ffffff", color, "#191919"])
        image = ax.imshow(np.ma.masked_equal(density, 0), cmap=ramp, vmin=-0.6, vmax=1.35,
                          interpolation="nearest")
        ax.set_title(f"{title}, {n} parties", loc="left", color=INK, fontsize=13)
        ax.axis("off")
        bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01, boundaries=np.linspace(0, 1, 101),
                           ticks=[0, 0.5, 1])
        bar.ax.set_yticklabels(["0 %", "50 %", "100 %"], color=MUTED, fontsize=9)
        bar.set_label("parties passées par la case", color=MUTED, fontsize=9)
        bar.outline.set_visible(False)
        for m in sorted(seen):
            if m.endswith(("_CITY", "_TOWN")):
                ox, oy = layout[m]
                ax.text(ox - x0 + load_map(m).square_width / 2, oy - y0 - 1.5,
                        m.replace("_", " ").title(), ha="center", va="bottom", color=INK, fontsize=9,
                        bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.8, "pad": 1})
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ── Tableaux et rythme ────────────────────────────────────────────────────────

def progression_figure(rows: list[tuple[str, list[dict]]], stop_at: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cols = list(LABELS)[:list(LABELS).index(stop_at) + 1]
    cols = [c for c in cols if any(c in g["milestones"] for _, games in rows for g in games)]
    rates = np.array([[sum(c in g["milestones"] for g in games) / len(games) for c in cols]
                      for _, games in rows])
    ramp = LinearSegmentedColormap.from_list("bleu", ["#f3f7fd", "#8fbcf0", TEACHER, "#134f97"])
    fig, ax = plt.subplots(figsize=(1.25 * len(cols) + 3, 0.46 * len(rows) + 1.6), facecolor=SURFACE)
    ax.pcolormesh(rates, cmap=ramp, vmin=0, vmax=1, edgecolor=SURFACE, linewidth=2)
    for y, (_, games) in enumerate(rows):
        for x, rate in enumerate(rates[y]):
            ax.text(x + 0.5, y + 0.5, f"{round(rate * len(games))}/{len(games)}", ha="center",
                    va="center", fontsize=10, color="#ffffff" if rate > 0.55 else INK)
    ax.set_xticks(np.arange(len(cols)) + 0.5, [LABELS[c] for c in cols], color=INK, fontsize=10)
    ax.set_yticks(np.arange(len(rows)) + 0.5, [name for name, _ in rows], color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Parties qui atteignent chaque jalon", loc="left", color=INK, fontsize=13, pad=12)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def pace_figure(teachers: list[dict], students: list[dict], name: str, stop_at: str, out: Path) -> None:
    """Actions (médiane, quartiles) jusqu'à chaque jalon, parties qui l'atteignent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = list(LABELS)[:list(LABELS).index(stop_at) + 1]
    cols = [c for c in cols if all(sum(c in g["milestones"] for g in games) >= 4
                                   for games in (teachers, students))]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(cols) + 1.5), facecolor=SURFACE)
    for games, color, dy, label in ((teachers, TEACHER, -0.14, "Professeur (10 % de bruit)"),
                                    (students, STUDENT, 0.14, f"Élève ({name})")):
        for y, c in enumerate(cols):
            steps = [g["milestones"][c] for g in games if c in g["milestones"]]
            low, mid, high = statistics.quantiles(steps, n=4)
            ax.plot([low, high], [y + dy, y + dy], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(mid, y + dy, "o", color=color, markersize=9, markeredgecolor=SURFACE,
                    markeredgewidth=2, label=label if y == 0 else None)
    ax.set_yticks(range(len(cols)), [LABELS[c] for c in cols], color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}".replace(",", " "))
    ax.tick_params(length=0, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("actions depuis le début (point : médiane, trait : moitié centrale des parties)",
                  color=MUTED, fontsize=9)
    ax.set_title("Actions jusqu'à chaque jalon", loc="left", color=INK, fontsize=13, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=10,
              labelcolor=INK)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ── Commande ──────────────────────────────────────────────────────────────────

def _games(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="runs/student/<nom>/model.pt")
    p.add_argument("--seeds", default="700-703", help="parties rejouées (la 1re est filmée)")
    p.add_argument("--stop-at", default="beat_misty")
    p.add_argument("--max-steps", type=int, default=30_000)
    p.add_argument("--teacher-data", type=Path, default=Path("data/student/misty"),
                   help="parties du professeur, pour les taux et le rythme")
    p.add_argument("--compare", action="append", help="modèles du tableau (répétable)")
    p.add_argument("--no-replay", action="store_true", help="tableau et rythme seulement")
    p.add_argument("--workers", type=int, default=4)


def run(args: argparse.Namespace) -> int:
    name = Path(args.model).parent.name
    out = Path("figures") / name
    out.mkdir(parents=True, exist_ok=True)
    evals = Path("logs/eval/student")
    teacher_games = [_games(f) for f in sorted(args.teacher_data.glob("seed_*.json"))]
    rows = [("professeur (10 % de bruit)", teacher_games)]
    for model in args.compare or [name]:
        if (evals / f"{model}.json").exists():
            rows.append((model, _games(evals / f"{model}.json")))
        rows += [(f"{model}, graines {seeds}", _games(path))
                 for seeds, path in seed_evaluations(evals, model).items()]
    fresh = evals / f"{name}-fresh.json"
    if fresh.exists():
        rows.append((f"{name}, parties vierges", _games(fresh)))
    progression_figure(rows, args.stop_at, out / "progression.png")
    own = [games for label, games in rows if label.split(",")[0] == name]
    if not own:
        raise SystemExit(f"aucune évaluation de {name} dans {evals}")
    pace_figure(teacher_games, own[-1], name, args.stop_at, out / "rythme.png")
    if not args.no_replay:
        seeds = parse_seeds(args.seeds)
        jobs = [(model, seed, args.stop_at, args.max_steps, seed == seeds[0])
                for seed in seeds for model in (None, args.model)]
        ctx = multiprocessing.get_context("forkserver")
        with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
            games = list(pool.map(capture, jobs))
        teachers = [g for g in games if not g["student"]]
        students = [g for g in games if g["student"]]
        routes_figure(teachers, students, name, out / "trajets.png")
        video(teachers[0], students[0], args.stop_at, out / "video.mp4")
        for g in games:
            print(f"graine {g['seed']} {'élève' if g['student'] else 'professeur':10} "
                  f"{args.stop_at} : {g['milestones'].get(args.stop_at, 'non atteint')}")
    print("figures : " + ", ".join(str(f) for f in sorted(out.iterdir())))
    return 0
