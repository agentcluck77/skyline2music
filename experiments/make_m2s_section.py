"""Data for the "Melody -> skyline" section of the results page (outputs/listening/index.html).

Reads the results of melody2skyline.py (main run + --fresh) and audio2skyline.py (the Twinkle mp4 demo) and writes,
into outputs/listening/: viewer/m2s.js (notes in / read back + scores), img/m2s_* (silhouette, generated photo, read-back
overlay) and audio/m2s_* (original tune, tune read back from the image). Every card shows seed 0 of the frozen
design (gap2 encoding + ground-line decoder), whether it went well or not.

make_viewer.py calls this at the end; on its own:   .venv/bin/python experiments/make_m2s_section.py
Skips quietly (and the page hides the section) if outputs/m2s/ has not been generated.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
import shutil
import subprocess

import numpy as np
from PIL import Image

from s2m import core as C

M2S, LT = C.OUT / "m2s", C.OUT / "listening"
DEMO = M2S / "audio" / "twinkle_test"
NAMES = {
    "ode_to_joy": "Ode to Joy", "twinkle": "Twinkle Twinkle Little Star", "frere_jacques": "Frère Jacques",
    "amazing_grace": "Amazing Grace", "greensleeves": "Greensleeves", "fur_elise": "Für Elise",
    "scale_up_down": "Scale up and down (test)", "repeated_notes": "Repeated notes (test)", "big_leaps": "Big leaps (test)",
    "chicago_v4": "Chicago (v4 melody)", "doha_v4": "Doha (v4 melody)", "bangkok_v4": "Bangkok (v4 melody)",
    "mary_lamb": "Mary Had a Little Lamb", "row_your_boat": "Row, Row, Row Your Boat", "london_bridge": "London Bridge",
    "jingle_bells": "Jingle Bells", "hot_cross_buns": "Hot Cross Buns", "brahms_lullaby": "Brahms' Lullaby",
    "swan_lake": "Swan Lake (theme)", "beethoven_5": "Beethoven's 5th (opening)", "auld_lang_syne": "Auld Lang Syne",
    "minuet_in_g": "Minuet in G", "oh_susanna": "Oh! Susanna",
}


def jpg(src, dst, im=None):
    (im if im is not None else Image.open(src).convert("RGB")).save(dst, "JPEG", quality=85)


def card(X, cid, name, group, key, notes, steps, r, step_s, audio):
    """Images + data for one tune. X = the melody2skyline module with X.OUT pointing at the images."""
    img = LT / "img"
    Image.fromarray(X.silhouette(notes, steps, "gap2")).save(img / f"m2s_{cid}_sil.png", optimize=True)
    jpg(X.OUT / f"{key}.png", img / f"m2s_{cid}_gen.jpg")
    jpg(None, img / f"m2s_{cid}_read.jpg", Image.fromarray(X.overlay(key, r)))
    for role, src in audio.items():
        shutil.copy2(src, LT / "audio" / f"m2s_{cid}_{role}.wav")
    return dict(
        id=cid, name=name, group=group, step_s=step_s, steps=steps,
        notes=[[n["midi"], n["onset"], n["dur"]] for n in notes],
        dec=[[round(d["midi"], 2), round(d["onset"], 2), round(d["dur"], 2)] for d in r["decoded"]],
        corr=round(r["corr_own"], 2), recall=round(r["recall"], 3), exact=round(r["pitch_exact"], 3),
        n_in=r["n_in"], n_out=r["n_out"], audio=list(audio))  # pipeline order


def main():
    fresh_json, main_json = M2S / "m2s_fresh_results.json", M2S / "m2s_results.json"
    if not (fresh_json.exists() and main_json.exists()):
        print("make_m2s_section: no outputs/m2s results yet (run melody2skyline.py and --fresh); section skipped")
        (LT / "viewer" / "m2s.js").unlink(missing_ok=True)
        return
    import melody2skyline as X

    X.OUT = M2S
    for f in list((LT / "img").glob("m2s_*")) + list((LT / "audio").glob("m2s_*")):
        f.unlink()
    cards = []

    # the mp4 demo: recording -> notes (YIN) -> skyline -> read back
    if (DEMO / "twinkle_test.mp4").exists():
        import audio2skyline as A

        rec = LT / "audio" / "m2s_demo_rec_tmp.wav"
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", str(DEMO / "twinkle_test.mp4"), str(rec)], check=True)
        x = A.load(DEMO / "twinkle_test.mp4", 0, 15)
        notes, steps, _ = A.notes_from_pitch(*A.yin(x))
        X.OUT = DEMO
        dec, _, _ = X.decode("twinkle_test__gap2__s0", notes, steps, "gap2", ground=True)
        r = X.score(notes, steps, "gap2", dec)
        r.update(corr_own=C.envelope_corr(r["env"], r["env_in"]), decoded=dec)
        cards.append(card(X, "demo", "Twinkle Twinkle Little Star, from an mp4", "demo", "twinkle_test__gap2__s0",
                          notes, steps, r, A.STEP_S,
                          dict(rec=rec, found=DEMO / "twinkle_test_extracted.wav", out=DEMO / "twinkle_test_decoded.wav")))
        rec.unlink()
        X.OUT = M2S

    fr = json.load(open(fresh_json))["results"]
    for m, seq in X.FRESH.items():
        notes, steps = X.to_notes(seq)
        cards.append(card(X, f"fresh_{m}", NAMES.get(m, m), "fresh", f"fresh_{m}__gap2__s0", notes, steps,
                          fr[f"fresh_{m}__gap2__s0"], C.STEP_S,
                          dict(inp=M2S / f"fresh_{m}_input.wav", out=M2S / f"fresh_{m}_decoded.wav")))
    mr = json.load(open(main_json))["results"]
    for m, (notes, steps) in X.melodies().items():
        cards.append(card(X, m, NAMES.get(m, m), "design", f"{m}__gap2__s0", notes, steps, mr[f"{m}__gap2__s0|ground"],
                          C.STEP_S, dict(inp=M2S / f"{m}_input.wav", out=M2S / f"{m}_decoded.wav")))

    fs = json.load(open(fresh_json))["summary"]
    summary = dict(corr=round(fs["corr_own"], 2), top1=fs["top1"], recall=fs["recall"], exact=fs["pitch_exact"],
                   n_tunes=len(X.FRESH), n_images=len(fr))
    (LT / "viewer" / "m2s.js").write_text("window.M2S = " + json.dumps(dict(cards=cards, summary=summary)) + ";\n")
    print(f"make_m2s_section: {len(cards)} tunes -> {LT / 'viewer' / 'm2s.js'}")


if __name__ == "__main__":
    main()
