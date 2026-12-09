#!/usr/bin/env python3
"""Top-down GIFs of the GIF scenes: Baseline | MPC Ver3 | PC-Diffuser side by side on the same scene and condition.

    .venv/bin/python analysis/render_gifs.py --runs runs/gif --out results/gifs

Input per scene (repro/run.py --set gif): <role>.run.json (run result), <role>.scene.json (every 0.1 s: ego and
objects), <role>.map.json (lanes around the drive). Output: <out>/<scene>.gif, played at 2x real time
(one frame per 0.2 s at 10 frames/s). Scenes and the rule that picked each: repro/gif_scenes.json.
Drawing (colours as in the final presentation): ego = Baseline grey / MPC Ver3 orange-red / PC-Diffuser blue, with its
path over the last 3 s; dark grey box = the scenario's event vehicle; light grey boxes = other traffic; red x = first
at-fault collision; darker road = lanes on the scenario route.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCENES = json.loads((ROOT / "repro" / "gif_scenes.json").read_text())["scenes"]
ROLES = (("baseline", "Baseline", "#7d7f86"), ("kmpc", "MPC Ver3", "#c4420f"), ("pcd", "PC-Diffuser", "#2457d6"))
EVENT_C, OTHER_C, LANE_C, ROUTE_C, INTER_C, INK = "#3a3b3f", "#c4c4c4", "#efece6", "#ddd8ce", "#f3f1ec", "#222222"
HIT_C, BG = "#d62728", "#f7f6f2"
HALF = 32.0      # half width of the view [m]
AHEAD = 12.0     # view centre this far ahead of the ego [m]
STRIDE = 2       # one frame per 0.2 s
FPS = 10


def box(x, y, h, length, width):
    c, s = math.cos(h), math.sin(h)
    pts = [(length / 2, width / 2), (-length / 2, width / 2), (-length / 2, -width / 2), (length / 2, -width / 2)]
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in pts]


def outcome_text(run, dt=0.1):
    o = run["outcome"]
    if o.get("at_fault"):
        return f"at-fault collision at {o['first_at_fault_step'] * dt:.1f} s"
    if o.get("abnormal_stop"):
        return "abnormal stop"
    return "no collision"


def render(scene, d, out):
    panels = []
    for role, label, color in ROLES:
        run = json.loads((d / f"{role}.run.json").read_text())
        sc = json.loads((d / f"{role}.scene.json").read_text())
        mp = json.loads((d / f"{role}.map.json").read_text())
        panels.append((role, label, color, run, sc, mp))
    n = max(p[4]["n_steps"] for p in panels)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.9), dpi=80, facecolor=BG)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.02, wspace=0.04)
    info = SCENES[scene]
    fig.suptitle(info["title"] + "   ·   Validation set, log " + info["token"].split(":")[1][:4] + "   ·   2x speed",
                 fontsize=12, color=INK, y=0.97)
    dyn = []
    for ax, (role, label, color, run, sc, mp) in zip(axes, panels):
        for ln in mp["lanes"]:
            ax.add_patch(Polygon(ln["polygon"], closed=True, facecolor=ROUTE_C if ln["in_route"] else LANE_C,
                                 edgecolor="#cfcfcf", lw=0.4, zorder=0))
        for pg in mp["intersections"]:
            ax.add_patch(Polygon(pg, closed=True, facecolor=INTER_C, edgecolor="none", zorder=-1))
        ax.set_aspect("equal")
        ax.set_facecolor("white")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#bbbbbb")
        ax.set_title(f"{label}\n{outcome_text(run)}", fontsize=10.5, color=color, fontweight="bold")
        dyn.append({"ax": ax, "sc": sc, "color": color, "patches": [], "trail": ax.plot([], [], color=color, lw=2,
                                                                                         zorder=3)[0],
                    "label": ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=9.5, color=INK,
                                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2)),
                    "col_step": run["outcome"].get("first_at_fault_step") if run["outcome"].get("at_fault") else None,
                    "hit": None})

    def frame(k):
        for p in dyn:
            sc = p["sc"]
            i = min(k * STRIDE, sc["n_steps"] - 1)
            e = sc["ego"][i]
            for patch in p["patches"]:
                patch.remove()
            p["patches"] = []
            ax = p["ax"]
            for o in sc["objects"][i]["objects"]:
                c = EVENT_C if o["event"] else OTHER_C
                p["patches"].append(ax.add_patch(Polygon(box(o["x"], o["y"], o["heading"], o["length"], o["width"]),
                                                         closed=True, facecolor=c, edgecolor="white", lw=0.6, zorder=4)))
            es = sc["ego_size"]
            p["patches"].append(ax.add_patch(Polygon(box(e["x"], e["y"], e["heading"], es["length"], es["width"]),
                                                     closed=True, facecolor=p["color"], edgecolor="white", lw=0.8,
                                                     zorder=5)))
            if p["col_step"] is not None and i >= p["col_step"] and p["hit"] is None:
                c = sc["ego"][p["col_step"]]
                p["hit"] = ax.plot([c["x"]], [c["y"]], marker="X", ms=13, color=HIT_C, mec="white", mew=1.2,
                                   zorder=6)[0]
            j0 = max(0, i - 30)
            p["trail"].set_data([q["x"] for q in sc["ego"][j0:i + 1]], [q["y"] for q in sc["ego"][j0:i + 1]])
            cx = e["x"] + AHEAD * math.cos(e["heading"])
            cy = e["y"] + AHEAD * math.sin(e["heading"])
            ax.set_xlim(cx - HALF, cx + HALF)
            ax.set_ylim(cy - HALF, cy + HALF)
            p["label"].set_text(f"t = {i * sc['dt']:.1f} s   v = {e['v']:.1f} m/s")
        return []

    anim = FuncAnimation(fig, frame, frames=range(math.ceil(n / STRIDE)), blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out), writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(out, math.ceil(n / STRIDE), "frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory with one folder per GIF scene")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for scene in SCENES:
        render(scene, Path(a.runs) / scene, Path(a.out) / f"{scene}.gif")


if __name__ == "__main__":
    main()
