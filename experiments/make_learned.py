"""Images, audio and data for the report's Part 4 (docs/index.html, "What we learned"). No model runs: it reads the
results of iter2.py roundtrip, melody_v4.py and melody2skyline.py, so run those (and make_viewer.py) first.

    .venv/bin/python experiments/make_learned.py

Writes docs/assets/learned/: data.js (window.LEARNED), *.jpg / *.png and *.m4a.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
import subprocess
import tempfile

from PIL import Image

import export_site
import iter2
import melody2skyline as X
from s2m import core as C

DST = Path(__file__).resolve().parents[1] / "docs" / "assets" / "learned"


def save_audio(name, notes):
    ns = [dict(midi=int(round(n["midi"])), onset=max(0, int(round(n["onset"]))), dur=max(1, int(round(n["dur"]))),
               kind="lead", vel=90, xc=C.CW / 2, layer=2) for n in notes]
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        C.save_wav(wav, C.render_notes(ns, C.CW))
        subprocess.run(export_site.encoder()(wav, DST / f"{name}.m4a"), check=True)


def read_back(npz_stem, notes, steps, enc):
    """Same cleanup as iter2.py's round trip: every building SAM3 kept counts."""
    return X.decode(npz_stem, notes, steps, enc)[0]


def main():
    DST.mkdir(parents=True, exist_ok=True)
    out = {}

    # 1 + 2: notes over the photo, x = position in the photo
    sky = json.loads((C.OUT / "listening" / "viewer" / "data.js").read_text().split("=", 1)[1].strip().rstrip(";"))
    keep = ("t0", "t1", "x0", "x1", "midi", "landmark")
    for city in ("rotterdam", "bangkok"):
        c = next(c for c in sky["cities"] if c["city"] == city)
        out[city] = dict(W=c["W"], sweep=c["v2_sweep_s"], naive=[round(m, 1) for m in c["naive"]["midi"][::2]], naive_end=c["naive"]["end_s"],
                         **{v: [{k: n[k] for k in keep if k in n} for n in ns if not n.get("passing")]
                            for v, ns in (("v2", c["v2"]), ("v3", c["v3"]["lead"]), ("v4", c["v4"]["lead"]))})

    # 3: brightness and sky saturation of all 18 photos
    names = {c["city"]: c["name"] for c in sky["cities"]}
    out["sky"] = [dict(name=names[c["city"]], city=c["city"], mode=c["mode"], lum=round(c["luminance"], 2), sat=round(c["sky_saturation"], 2))
                  for t in ("", "_heldout", "_heldout2")
                  for c in json.load(open(iter2.IT / f"melody_v4_stats{t}.json"))["cities"]]

    # 4: Twinkle under two skies. These images carry the tune poorly (contour r 0.08 and 0.33), so they only show the
    # mode: what we asked the sky for, what it read back as, and how the tune sounds in each
    res = json.load(open(X.OUT / "m2s_results.json"))["results"]
    notes, _ = X.melodies()["twinkle"]
    major = C.MODES["ionian"]
    assert all((n["midi"] - 60) % 12 in major for n in notes)  # written in C major
    out["twinkle"] = []
    for mode in ("aeolian", "lydian"):
        k = f"twinkle__gap__{mode}"
        Image.open(X.OUT / f"{k}.png").convert("RGB").save(DST / f"twinkle_{mode}.jpg", quality=88)
        out["twinkle"].append(dict(asked=mode, got=res[f"{k}|raw"]["mode_out"]))
    for mode in sorted({m for d in out["twinkle"] for m in d.values()}):
        save_audio(f"twinkle_in_{mode}", [dict(n, midi=n["midi"] - major[major.index((n["midi"] - 60) % 12)]
                                               + C.MODES[mode][major.index((n["midi"] - 60) % 12)]) for n in notes])

    # 5: Ode to Joy at three ControlNet strengths, same seed
    notes, steps, lo, hi = iter2.roundtrip_cases()["ode_to_joy"]
    Image.fromarray(C.silhouette(notes, steps, lo, hi)).save(DST / "ode_sil.png")
    save_audio("ode_input", notes)
    rt = json.load(open(iter2.IT / "roundtrip_results.json"))
    rt = rt if isinstance(rt, list) else rt["results"]
    out["ode"] = []
    for s in iter2.SCALES:
        p = iter2.gen_path("ode_to_joy", s, 1)
        dec = read_back(str(p.resolve())[:-4], notes, steps, "base")
        Image.open(p).convert("RGB").save(DST / f"ode_{s:.1f}.jpg", quality=88)
        save_audio(f"ode_{s:.1f}", dec)
        rows = [r for r in rt if r["scale"] == s]
        me = next(r for r in rows if r["case"] == "ode_to_joy" and r["seed"] == 1)
        out["ode"].append(dict(scale=s, r=round(me["corr_own"], 2), top1=me["top1"], right=sum(r["top1"] for r in rows), n=len(rows)))

    (DST / "data.js").write_text("window.LEARNED = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print({k: out[k] for k in ("twinkle", "ode")})
    for f in sorted(DST.iterdir()):
        print(f"  {f.name} {f.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
