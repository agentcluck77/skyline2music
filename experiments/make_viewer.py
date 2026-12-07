"""Interactive version of fig_melody_v3/v4.png: every city on one page, photo + piano rolls, with a playhead that
moves across the photo and the roll while the audio plays (v4, v3, v2 or the naive baseline). Covers every city:
the 4 tuning photos, then data/heldout/ and data/heldout2/ (labelled on the page).

Run after `experiments/iter2.py extract`:   .venv/bin/python experiments/make_viewer.py
Writes outputs/listening/index.html (+ viewer/ data, audio, photos). Serve the folder over http
(see README); fetch() does not work from file://.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json

import numpy as np
from PIL import Image

from s2m import core as C
import iter2

LT = C.OUT / "listening"
VD = LT / "viewer"
for d in (VD, LT / "audio", LT / "img"):
    d.mkdir(parents=True, exist_ok=True)
THUMB_W = 1000
SPLITS = [("tune", "tuning photo"), ("heldout", "held-out"), ("heldout2", "fresh test")]


def note_name(m):
    return "C D E G A".split()[[0, 2, 4, 7, 9].index(m % 12)] + str(m // 12 - 1)


def melody_line(notes):
    return [n for n in sorted(notes, key=lambda n: n["onset"]) if n.get("role", "lead") == "lead"]


def slim(n, bld_of, step_s, seg_of=None):
    """Note for the page, in seconds. bld = index into kept (-1 for bass / pad), seg = 1 + outline segment."""
    out = dict(t0=round(n["onset"] * step_s, 4), t1=round((n["onset"] + n["dur"]) * step_s, 4), midi=n["midi"],
               x0=float(n["x0"]), x1=float(n["x1"]), bld=bld_of.get(n["mask"], -1), layer=n["layer"])
    for k in ("role", "landmark", "passing"):
        if n.get(k):
            out[k] = n[k]
    if seg_of is not None and n.get("role") == "lead":
        out["seg"] = seg_of[(n["mask"], float(n["x0"]))]
    return out


site = []
for split, city in [(sp, c) for sp, _ in SPLITS for c in iter2.cities(sp)]:
    masks, scores, depth, img = iter2.load_city(city)
    H, W = masks.shape[1:]
    kept, _ = C.select_buildings(masks, scores, depth, dedupe="contain")
    C.add_depth_uncertainty(kept, masks, np.load(C.OUT / "depth" / f"{city}_tta.npy"))
    layer, _ = C.depth_layers(kept, "adaptive")
    v2 = C.build_notes(kept, H, W, layer)
    v3 = C.build_notes_v3(kept, masks, H, W, layer)
    v4, meta = C.build_notes_v4(kept, masks, H, W, layer, img)
    bld_of = {b["i"]: j for j, b in enumerate(kept)}
    assert len(kept) < 255 and len(v3) < 255, "label maps are uint8"

    # audio: the three versions, all starting at t = 0 with note onset * STEP_S
    a3 = C.render_notes(v3, W)
    end3 = max(n["onset"] + n["dur"] for n in v3) * C.STEP_S
    curve = C.naive_curve(kept, masks, H, W)
    C.save_wav(LT / "audio" / f"{city}_v3.wav", a3)
    C.save_wav(LT / "audio" / f"{city}_v2.wav", C.render_notes(v2, W))
    C.save_wav(LT / "audio" / f"{city}_v4.wav", C.render_notes(v4, W, meta["step_s"]))
    C.save_wav(LT / "audio" / f"{city}_naivesweep.wav",
               np.concatenate([C.render_naive(curve, end3), np.zeros((int(1.5 * C.SR), 2), np.float32)]))

    # photo + label maps at display resolution. seg = 1 + index of the v3 lead note whose outline segment covers
    # the pixel; bld = 1 + index into `kept` (smaller masks drawn last so they win where masks overlap)
    tw = min(THUMB_W, W)
    th = round(H * tw / W)
    img.resize((tw, th), Image.LANCZOS).save(LT / "img" / f"{city}_view.jpg", quality=88)
    seg = np.zeros((H, W), np.uint8)
    lead = [n for n in v3 if n["role"] == "lead"]
    for k, n in enumerate(lead):
        m = masks[n["mask"]].copy()
        m[:, :int(n["x0"])] = False
        m[:, int(n["x1"]):] = False
        seg[m] = k + 1
    bld = np.zeros((H, W), np.uint8)
    for j in sorted(range(len(kept)), key=lambda j: -masks[kept[j]["i"]].sum()):
        bld[masks[kept[j]["i"]]] = j + 1
    rs = lambda a: np.asarray(Image.fromarray(a).resize((tw, th), Image.NEAREST))
    (VD / f"{city}.bin").write_bytes(rs(seg).tobytes() + rs(bld).tobytes())

    seg_of = {(n["mask"], float(n["x0"])): k + 1 for k, n in enumerate(lead)}
    S3, S4 = C.STEP_S, meta["step_s"]
    line3, line2 = melody_line(v3), sorted(v2, key=lambda n: n["onset"])
    i3, i2 = np.array([C.SCALE.index(n["midi"]) for n in line3]), np.array([C.SCALE.index(n["midi"]) for n in line2])
    site.append(dict(
        city=city, name=C.city_name(city), split=split, W=W, H=H, w=tw, h=th,
        v4=dict(lead=[slim(n, bld_of, S4, seg_of) for n in v4 if n["role"] == "lead"],
                acc=[slim(n, bld_of, S4) for n in v4 if n["role"] == "acc"],
                band=[slim(n, bld_of, S4) for n in v4 if n["role"] in ("bass", "pad")],
                chords=["I II III IV V VI VII".split()[d] for d in meta["chords"]], bar_s=C.BAR * S4,
                mode=meta["mode"], bpm=meta["bpm"]),
        v3=dict(lead=[slim(n, bld_of, S3, seg_of) for n in lead], acc=[slim(n, bld_of, S3) for n in v3 if n["role"] == "acc"]),
        v2=[slim(n, bld_of, S3) for n in v2], v2_sweep_s=(C.N_STEPS - 1) * S3,
        naive=dict(end_s=end3, midi=[float(v) for v in curve[np.linspace(0, W - 1, 400).astype(int)]]),
        stats=dict(
            v3_range=f"{note_name(C.SCALE[i3.min()])}–{note_name(C.SCALE[i3.max()])}",
            v2_range=f"{note_name(C.SCALE[i2.min()])}–{note_name(C.SCALE[i2.max()])}",
            v3_leap=round(float(np.abs(np.diff(i3)).mean()), 2), v2_leap=round(float(np.abs(np.diff(i2)).mean()), 2),
            n_lead=len(lead), n_acc=len(v3) - len(lead), n_buildings=len(kept),
            landmarks=[note_name(n["midi"]) for n in lead if n.get("landmark")])))
    print("prepared", city, f"{tw}x{th}", len(lead), "segments")

(VD / "data.js").write_text("window.SKY = " + json.dumps(dict(cities=site, splits=dict(SPLITS))) + ";\n")
(LT / "index.html").write_text((Path(__file__).parent / "viewer.html").read_text())
print("wrote", LT / "index.html")

import make_m2s_section  # the "Melody -> skyline" section (skipped if outputs/m2s/ is not there)

make_m2s_section.main()
