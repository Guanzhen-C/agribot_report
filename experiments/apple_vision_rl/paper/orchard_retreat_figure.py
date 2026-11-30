"""Draw native wrist frames and measured handoff evidence for the paper."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from task_vla_wire import Action
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


ROLES = ("short_only", "learned_value")


def panel(native, crossing, fitted, adapted, out):
    evidence = out.with_suffix(".json")
    if out.exists() or evidence.exists():
        raise FileExistsError("Use a fresh figure and receipt path")
    roster, crossed, bench, study = map(read, (native, crossing, fitted, adapted))
    motion = crossed["measured_motion"]
    inputs = fingerprints([native, crossing, fitted, adapted, Path(__file__)])
    frames = {}
    i = int(Action.MOVE_TO_TRAY)
    for role in ROLES:
        row, = [r for r in roster["rows"] if r["id"].endswith("_"+role)]
        trial = Path(row["run"])
        e = read(trial / "harvest.json")["events"]
        for phase in ("attached", "clear"):
            step, = [v for v in e if v["event"] == "task_policy_step" and v["guard_state"] == phase]
            raw = trial / "whole_task/raw" / Path(step["model_input"]).name
            with np.load(raw, allow_pickle=False) as obs:
                if int(obs["depth_stamp_ns"]) != step["wrist_stamp_ns"]:
                    raise ValueError("Use only the actual synchronized Gazebo wrist frame")
                frames[role, phase] = obs["wrist_rgb"]
            inputs |= fingerprints([raw])
            if inputs[str(raw)] != crossed["inputs"].get(str(raw)):
                raise ValueError("Only original factorial inputs may appear in the evidence figure")

    fig = plt.figure(figsize=(13.4, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1.05, 1.35))
    titles = {"short_only": "Downward retreat", "learned_value": "Short lift-out retreat"}
    colors = {"short_only": "#157d7c", "learned_value": "#ba6b38"}
    for row, role in enumerate(ROLES):
        for col, phase in enumerate(("attached", "clear")):
            a = fig.add_subplot(grid[row, col])
            a.imshow(frames[role, phase])
            a.set_title(("Before / " if col == 0 else "After / ") + titles[role], fontsize=10)
            a.set_xticks([])
            a.set_yticks([])
            for spine in a.spines.values():
                spine.set_color(colors[role])
                spine.set_linewidth(1.3)
    a = fig.add_subplot(grid[:, 2])
    for r, tag in enumerate(ROLES):
        x,y,z = 1000*np.asarray(motion[tag]["delta_tcp_m"])
        horizontal = np.hypot(x,y)
        a.annotate("", xy=(horizontal,z), xytext=(0,0),
                   arrowprops=dict(arrowstyle="-|>",color=colors[tag],lw=2.2,mutation_scale=15))
        a.scatter([horizontal],[z],s=28,color=colors[tag],zorder=3)
        a.annotate(f'{motion[tag]["displacement_m"]*1000:.1f} mm', (horizontal,z),
                   xytext=(4, -13 if r == 0 else 7), textcoords="offset points", color=colors[tag], fontsize=9)
    a.axhline(0, color="#8c969c", linewidth=.7)
    a.set(xlim=(-4,68), ylim=(-46,16), xlabel="Horizontal displacement (mm)", ylabel="Vertical displacement (mm)",
          title="Measured endpoint offsets")
    a.grid(alpha=.24)
    a.set_aspect("equal", adjustable="box")

    a = fig.add_subplot(grid[:, 3])
    names = [("Frozen", "frozen"), ("Legacy / 192", "legacy_flow_192"),
             ("New data / 96", "measured_flow_96"), ("Paired loss / 96", "measured_contrast_96")]
    rows = [next(r for r in bench["earlier_native_replay"][k] if r["case"].endswith("_learned_value")) for _, k in names]
    def intended_margin(row):
        return row["scores"][i]-max(v for k, v in enumerate(row["scores"]) if k != i)

    raw_margins = [intended_margin(r) for r in rows]
    norm, = [r for r in study["native_diagnostic"]["normalized_travel"] if r["case"].endswith("_learned_value")]
    margins = [*raw_margins, intended_margin(norm)]
    a.barh(range(len(margins)), margins, color=["#ba6b38"]*4+["#157d7c"], height=.56)
    for y, m in enumerate(margins):
        a.text(m-.06 if m>0 else .19, y, f"{m:+.2f}", va="center",
               ha="right" if m>0 else "left", color="white" if m>0 else "black", fontsize=9)
    a.set_yticks(range(len(margins)), [*[n for n, _ in names], "Measured normalization"])
    a.invert_yaxis()
    a.axvline(0, color="#353b3e",linewidth=.8)
    a.axvline(.12,color="#356ca5",linewidth=1,linestyle="--",label="Minimum margin")
    limit = max(.4,*margins)+.19
    a.set(xlim=(-.21,limit), xlabel="MOVE_TO_TRAY score minus strongest rival",
          title="Same recorded failed input")
    a.grid(axis="x",alpha=.24)
    a.legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("Retreat geometry changes the measurements at a legal fruit-transfer boundary", fontsize=15)
    require_hashes(inputs)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    save(evidence, dict(inputs=inputs | fingerprints([out]), original=raw_margins, normalized=margins[-1],
         scope="Left: native simulator images and movement endpoints, not linearly interpolated trajectories. "
               "Right: offline scores on one previously exposed input; the normalization was not executed by the robot."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "crossing", "fit", "adapted", "output"):
        p.add_argument("--"+k, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    with sealed_hash_session():
        panel(a.native, a.crossing, a.fit, a.adapted, a.output)
