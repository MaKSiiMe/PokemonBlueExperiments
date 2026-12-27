"""Courbe des versions du professeur : docs/diagrams/teacher_history.json → .svg.

`--add <rapport> --name … --date …` ajoute une évaluation (`report.json` de `pokeblue eval`)
aux données versionnées ; sans argument, le SVG est redessiné. Un point : action médiane à
laquelle un jalon est atteint, parmi les parties qui l'atteignent.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "docs" / "diagrams"
STEPS = (("beat_brock", "Brock"), ("beat_misty", "Misty"), ("beat_lt_surge", "Lt. Surge"), ("beat_erika", "Erika"),
         ("beat_koga", "Koga"), ("beat_sabrina", "Sabrina"), ("beat_blaine", "Blaine"),
         ("beat_viridian_giovanni", "Giovanni"), ("beat_lance", "Elite Four"), ("beat_champion", "Champion"))
W, H, LEFT, RIGHT, TOP, BOTTOM = 900, 460, 100, 150, 74, 46
X_MAX, X_TICK = 80_000, 20_000
STYLE = """
  .bg{fill:#fff}.t{fill:#191919}.s{fill:#666}.g{stroke:#e6e6e6}
  .c0{stroke:#257de0;fill:#257de0}.c1{stroke:#f47230;fill:#f47230}.c2{stroke:#00b894;fill:#00b894}
  .ring{stroke:#fff}
  @media (prefers-color-scheme:dark){.bg{fill:#191919}.t{fill:#efefef}.s{fill:#9c9c9c}.g{stroke:#333}
  .c0{stroke:#338ced;fill:#338ced}.c1{stroke:#e76624;fill:#e76624}.c2{stroke:#00a888;fill:#00a888}.ring{stroke:#191919}}
  text{font:13px system-ui,-apple-system,"Segoe UI",sans-serif}.h{font-size:17px;font-weight:600}
  .l{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.g{stroke-width:1}
"""


def summary(report: Path, name: str, date: str, plot: bool) -> dict:
    results = json.loads(report.read_text(encoding="utf-8"))["results"]
    reached = {k: [r["milestones"][k] for r in results if k in r["milestones"]] for k, _ in STEPS}
    return {"name": name, "date": date, "plot": plot, "runs": len(results),
            "reached": {k: len(v) for k, v in reached.items()},
            "median": {k: int(statistics.median(v)) for k, v in reached.items() if v}}


def draw(versions: list[dict]) -> str:
    def x(actions: float) -> float:
        return LEFT + actions / X_MAX * (W - LEFT - RIGHT)

    def y(step: int) -> float:
        return H - BOTTOM - step / len(STEPS) * (H - TOP - BOTTOM)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
           f'aria-label="Teacher versions: median actions to reach each milestone"><style>{STYLE}</style>',
           f'<rect class="bg" width="{W}" height="{H}"/>',
           '<text class="t h" x="24" y="30">Each version of the teacher goes further, then faster</text>',
           '<text class="s" x="24" y="51">Median actions to reach each milestone, from a new game '
           '(1 action = 0.4 s of game time)</text>']
    for i, (_, label) in enumerate(STEPS, 1):
        out.append(f'<line class="g" x1="{LEFT}" x2="{W - RIGHT}" y1="{y(i):.1f}" y2="{y(i):.1f}"/>'
                   f'<text class="s" x="{LEFT - 10}" y="{y(i) + 4:.1f}" text-anchor="end">{label}</text>')
    for tick in range(0, X_MAX + 1, X_TICK):
        out.append(f'<text class="s" x="{x(tick):.1f}" y="{H - 20}" text-anchor="middle">{tick:,}</text>')
    for c, v in enumerate(v for v in versions if v["plot"]):
        points = [(x(0), y(0))] + [(x(v["median"][k]), y(i)) for i, (k, _) in enumerate(STEPS, 1) if k in v["median"]]
        out.append(f'<polyline class="l c{c}" style="fill:none" points="'
                   + " ".join(f"{a:.1f},{b:.1f}" for a, b in points) + '"/>')
        a, b = points[-1]
        last = [k for k, _ in STEPS if k in v["median"]][-1]
        out.append(f'<circle class="c{c}" cx="{a:.1f}" cy="{b:.1f}" r="5"/>'
                   f'<circle class="ring" cx="{a:.1f}" cy="{b:.1f}" r="6" fill="none" stroke-width="2"/>')
        done = f'{v["reached"][last]}/{v["runs"]} games'
        note = f"{done}, then stuck" if last != STEPS[-1][0] else f'{v["median"][last]:,} · {done}'
        dy = 0 if last == STEPS[-1][0] else 18          # arrêtée en route : sous la ligne des autres
        out.append(f'<text class="t" x="{a + 12:.1f}" y="{b + dy:.1f}" font-weight="600">{v["name"]}</text>'
                   f'<text class="s" x="{a + 12:.1f}" y="{b + dy + 16:.1f}">{note}</text>')
    return "\n".join([*out, "</svg>\n"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--date")
    parser.add_argument("--table-only", action="store_true", help="gardée dans les données, pas tracée")
    args = parser.parse_args()
    data = DIR / "teacher_history.json"
    versions = json.loads(data.read_text(encoding="utf-8")) if data.exists() else []
    if args.add:
        new = summary(args.add, args.name, args.date, not args.table_only)
        versions = [v for v in versions if v["name"] != args.name] + [new]
        data.write_text(json.dumps(versions, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (DIR / "teacher_history.svg").write_text(draw(versions), encoding="utf-8")


if __name__ == "__main__":
    main()
