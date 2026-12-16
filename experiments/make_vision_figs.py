"""Pictures for the report's "Inside the vision pipeline" (Part 1) and "Why edges" (Part 2) in docs/index.html.
No model runs: it reads the saved SAM3 masks, depth maps and generated images, so run iter2.py extract and
melody2skyline.py fresh first.

    .venv/bin/python experiments/make_vision_figs.py

Writes docs/assets/vision/: {raw,clean,depth,layers,outline}.jpg for one city, and the edge map + two seeds of one tune.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
from PIL import Image

import iter2
import melody2skyline as X
from s2m import core as C

DST = Path(__file__).resolve().parents[1] / "docs" / "assets" / "vision"
CITY, TUNE = "rotterdam", "auld_lang_syne"
PAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#aec7e8",
       "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5"]
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def save(name, a):
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((1100, round(1100 * a.shape[0] / a.shape[1])), Image.LANCZOS).save(
        DST / f"{name}.jpg", quality=88)


def tint(img, masks, colors, alpha=.5, dim=.55):
    """Masks in colour with a white edge, biggest first so small ones stay visible; everything else dimmed."""
    out = np.asarray(img, float) * dim
    src = np.asarray(img, float)
    for i in sorted(colors, key=lambda i: -masks[i].sum()):
        out[masks[i]] = src[masks[i]] * (1 - alpha) + rgb(colors[i]) * alpha
        edge, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = np.ascontiguousarray(out)
        cv2.drawContours(out, edge, -1, (255, 255, 255), 2)
    return out


def main():
    DST.mkdir(parents=True, exist_ok=True)
    masks, scores, depth, img = iter2.load_city(CITY)
    H, W = masks.shape[1:]
    views = np.load(C.OUT / "depth" / f"{CITY}_tta.npy")
    kept, dropped = C.select_buildings(masks, scores, depth, dedupe="contain")
    C.add_depth_uncertainty(kept, masks, views)
    layer, info = C.depth_layers(kept, "adaptive")

    order = np.argsort([np.nonzero(m)[1].mean() if m.any() else 0 for m in masks])  # same colour before and after cleanup
    col = {int(i): PAL[j % len(PAL)] for j, i in enumerate(order) if masks[i].any()}
    save("raw", tint(img, masks, col))
    save("clean", tint(img, masks, {b["i"]: col[b["i"]] for b in kept}))

    d = views.mean(0)[..., None]
    save("depth", rgb("#f7f5fa") * (1 - d) + rgb("#2d1249") * d)
    save("layers", tint(img, masks, {b["i"]: C.LAYERS[int(l)]["color"] for b, l in zip(kept, layer)}))

    # the outline: which building is on top in each column, cut into segments, with the two height references
    segs, _, h_ref = C.outline_profile(kept, masks, H, W)
    base = float(np.percentile([b["bottom"] for b in kept], 90))
    a = np.ascontiguousarray(np.asarray(img, float) * .6)
    for j, s in enumerate(segs):
        m = masks[kept[s["owner"]]["i"]][:, s["x0"]:s["x1"]]
        ys = np.where(m.any(0), m.argmax(0), -1)
        pts = [(s["x0"] + k, int(y)) for k, y in enumerate(ys) if y >= 0]
        c = tuple(rgb("#ffd23f" if j % 2 else "#ffffff"))
        if len(pts) > 1:
            cv2.polylines(a, [np.array(pts, np.int32)], False, c, 6, cv2.LINE_AA)
    for y in (base, base - h_ref):
        for x in range(0, W, 26):
            cv2.line(a, (x, int(y)), (x + 13, int(y)), tuple(rgb("#e4b7ff")), 3)
    save("outline", a)
    owners = {s["owner"] for s in segs}
    print(dict(masks=len(masks), kept=len(kept), dropped={r: sum(f["reason"] == r for f in dropped) for r in {f["reason"] for f in dropped}},
               layers=np.bincount(layer, minlength=3).tolist(), info=info, segments=len(segs), on_outline=len(owners),
               hidden=len(kept) - len(owners), ground_pct=round(100 * base / H, 1), typical_pct=round(100 * (base - h_ref) / H, 1)))

    # Part 2: the edge map ControlNet gets, and two cities made from it
    notes, t = [], 0
    for m, dur in X.FRESH[TUNE]:
        if m is not None:
            notes.append(dict(midi=m, onset=t, dur=dur, layer=2))
        t += dur
    Image.fromarray(C.control_from_silhouette(X.silhouette(notes, t, "gap2"))).save(DST / "edges.png")
    for sd in X.SEEDS:
        Image.open(X.OUT / f"fresh_{TUNE}__gap2__s{sd}.png").convert("RGB").save(DST / f"seed{sd}.jpg", quality=88)
    for f in sorted(DST.iterdir()):
        print(f"  {f.name} {f.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
