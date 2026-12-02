"""v2 -> v3 melody mapping: (1) lead line follows the skyline outline, (2) landmarks ring, (3) pitch is
relative to the city's typical building instead of stretched to C3-C6.

Run after `experiments/iter2.py extract`:  .venv/bin/python experiments/melody_v3.py
Writes outputs/iter2/{city}_v3.wav, .mid, _notes.json, fig_melody_v3.png, melody_stats.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from s2m import core as C
import iter2

IT = iter2.IT


def stats(notes, lead_only):
    line = sorted((n for n in notes if not lead_only or n.get("role") == "lead"), key=lambda n: n["onset"])
    steps = max(n["onset"] + n["dur"] for n in notes)
    idx = np.array([n["idx"] for n in line])
    top = max(line, key=lambda n: n["idx"])
    return dict(notes=len(notes), melody_notes=len(line), seconds=steps * C.STEP_S,
                low=C.SCALE[idx.min()], high=C.SCALE[idx.max()], range_steps=int(idx.max() - idx.min()),
                mean_leap=float(np.abs(np.diff(idx)).mean()), peak_share=top["dur"] / steps)


def name(m):
    return "C D E G A".split()[[0, 2, 4, 7, 9].index(m % 12)] + str(m // 12 - 1)


rows, table = [], []
for city in iter2.cities():
    masks, scores, depth, img = iter2.load_city(city)
    H, W = masks.shape[1:]
    kept, _ = C.select_buildings(masks, scores, depth, dedupe="contain")
    C.add_depth_uncertainty(kept, masks, np.load(C.OUT / "depth" / f"{city}_tta.npy"))
    layer, _ = C.depth_layers(kept, "adaptive")
    v2 = C.build_notes(kept, H, W, layer)
    v3 = C.build_notes_v3(kept, masks, H, W, layer)
    C.save_wav(IT / f"{city}_v2.wav", C.render_notes(v2, W))
    C.save_wav(IT / f"{city}_v3.wav", C.render_notes(v3, W))
    C.save_midi(IT / f"{city}_v3.mid", v3)
    C.save_json(IT / f"{city}_v3_notes.json", dict(H=H, W=W, n_steps=C.N_STEPS, step_s=C.STEP_S, notes=v3))
    s2, s3 = stats(v2, False), stats(v3, True)
    table.append(dict(city=city, v2=s2, v3=s3))
    rows.append(dict(city=city, img=img, masks=masks, v2=v2, v3=v3, runs=C.skyline_runs(kept, masks, H, W), kept=kept))

# ---------------- figure: outline segments on the photo, then v2 / v3 piano rolls on a shared x axis
fig = plt.figure(figsize=(15, 6.2 * len(rows)))
gs = fig.add_gridspec(3 * len(rows), 1, height_ratios=[1.2, .9, .9] * len(rows), hspace=.45)
cmap = plt.get_cmap("tab20")
for r, R in enumerate(rows):
    H, W = R["masks"].shape[1:]
    ov = np.asarray(R["img"]).astype(float) * .55
    lead_masks = {n["mask"] for n in R["v3"] if n["role"] == "lead"}
    for n in R["v3"]:
        if n["role"] == "acc":
            m = R["masks"][n["mask"]]
            ov[m] = .6 * ov[m] + .4 * 90
    for j, (o, x0, x1) in enumerate(R["runs"]):
        if o < 0:
            continue
        m = R["masks"][R["kept"][o]["i"]].copy()
        m[:, :x0] = False
        m[:, x1:] = False
        ov[m] = .35 * ov[m] + .65 * np.array(cmap(j % 20)[:3]) * 255
    a = fig.add_subplot(gs[3 * r])
    a.imshow(ov.astype(np.uint8), extent=(0, W, H, 0), aspect="auto")
    a.set_title(f"{R['city']}: coloured = outline segments (each plays one lead note), grey = accompaniment", fontsize=11)
    a.axis("off")
    for k, (tag, notes) in enumerate((("v2: every building in left-to-right order", R["v2"]),
                                      ("v3: lead follows the outline (dark, landmarks orange), accompaniment (light grey)",
                                       R["v3"]))):
        b = fig.add_subplot(gs[3 * r + 1 + k])
        for n in notes:
            if tag.startswith("v2"):
                col, hgt_ = C.LAYERS[n["layer"]]["color"], .9
            elif n["role"] == "lead":
                col, hgt_ = ("#e4572e" if n.get("landmark") else "#1d3557"), .9
            else:
                col, hgt_ = "#b8c2cf", .5
            b.barh(n["midi"], n["dur"], left=n["onset"], height=hgt_, color=col, edgecolor="k", lw=.3)
        if tag.startswith("v3"):
            lead = sorted((n for n in notes if n["role"] == "lead"), key=lambda n: n["onset"])
            b.step([n["onset"] for n in lead] + [lead[-1]["onset"] + lead[-1]["dur"]],
                   [n["midi"] for n in lead] + [lead[-1]["midi"]], where="post", c="#1d3557", lw=.7, alpha=.5)
            for n in lead:
                if n.get("landmark"):
                    b.annotate("landmark (held)", (n["onset"] + n["dur"] / 2, n["midi"] + 1.2), ha="center", fontsize=8,
                               color="#e4572e")
        b.set_xlim(0, max(x["onset"] + x["dur"] for x in notes) + 1)
        b.set_ylim(C.SCALE[0] - 2, C.SCALE[-1] + 4)
        b.set_yticks([48, 60, 72, 84], ["C3", "C4", "C5", "C6"])
        b.set_title(tag, fontsize=10, loc="left")
    b.set_xlabel("time (8th-note steps)")
fig.savefig(IT / "fig_melody_v3.png", dpi=95, bbox_inches="tight")
plt.close(fig)

C.save_json(IT / "melody_stats.json", table)
hdr = f"{'city':10s} {'ver':3s} {'notes':>5s} {'melody':>6s} {'secs':>5s} {'range':>9s} {'steps':>5s} {'mean leap':>9s} {'peak share':>10s}"
print(hdr)
for t in table:
    for v in ("v2", "v3"):
        s = t[v]
        print(f"{t['city']:10s} {v:3s} {s['notes']:>5d} {s['melody_notes']:>6d} {s['seconds']:>5.1f} "
              f"{name(s['low']):>4s}-{name(s['high']):<4s} {s['range_steps']:>5d} {s['mean_leap']:>9.2f} {100 * s['peak_share']:>9.1f}%")
