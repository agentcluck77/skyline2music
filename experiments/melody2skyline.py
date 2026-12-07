"""Feasibility study: melody -> skyline image (the reverse direction), on melodies that did NOT come from a skyline.

Questions
  Q1  Does melody -> silhouette -> Canny -> SD1.5 + ControlNet give a skyline for real tunes (public-domain songs,
      synthetic stress tests), not just for melodies that were read off a skyline?
  Q2  Can the melody be read back from the generated image (SAM3 -> buildings -> notes)? Scored as contour
      correlation, note recall / precision, pitch accuracy in semitones, and "which of the 12 melodies is this?".
  Q3  Encoding: the notebook-03 silhouette (overlapping boxes, "base") vs one building per note with a gap between
      neighbours ("gap"), so repeated notes stay separate buildings.
  Q4  Can v4's sky colour -> mode rule run backwards? Put the mode in the prompt as a sky description, read the sky
      saturation back with the same sky_saturation() the forward direction uses, and see which mode it gives.

    .venv/bin/python experiments/melody2skyline.py          # generate (cached), SAM3 (cached), score, figures
    .venv/bin/python experiments/melody2skyline.py --fresh  # the frozen gap2 design on 11 new tunes (~10 min)
Writes outputs/m2s/: images + masks, m2s_results.json, fig_m2s_*.png, decoded melodies as wav.
~112 images at ~25 s each on an M4 Pro (MPS), so ~50 min the first time; re-runs only redo what is missing.

Findings (Dec 5, 12 melodies x 2 seeds): the "gap2" encoding with the ground-line decoder reads the tune back with
contour r 0.89, picks the right tune 12/12 (100%), finds 87% of notes, 71% at the exact semitone (82% within 1.5).
Notebook-03 encoding: 0.76 / 96% / 80% / 60%. Fails on long runs of identical short notes (read as a waterfront).
Mode via sky: words in the prompt keep the order only loosely (rank r 0.77, 30% exact); img2img from a painted sky
gives flat diagrams instead of photos at strength 0.7 and 0.9, so it is not a usable route as is.
Fresh test (`--fresh`, 11 new public-domain tunes, design frozen): contour r 0.85, right tune 22/22 (100%, also among
all 23 tunes), 83% of notes found, 76% exact semitone (80% within 1.5). New failure: ControlNet sometimes moves the whole
skyline up (Oh Susanna seed 1), and the decoder assumes the ground line stays where the silhouette put it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from s2m import core as C

OUT = C.OUT / "m2s"
OUT.mkdir(parents=True, exist_ok=True)
R = None  # rest

# ---------------------------------------------------------------- melodies: (midi or R, length in 8th notes)
# Public-domain tunes (traditional / 18th-19th century), opening phrases, typed in by hand.
TUNES = {
    "ode_to_joy": [(64, 2), (64, 2), (65, 2), (67, 2), (67, 2), (65, 2), (64, 2), (62, 2), (60, 2), (60, 2), (62, 2),
                   (64, 2), (64, 3), (62, 1), (62, 4)],
    "twinkle": [(60, 2), (60, 2), (67, 2), (67, 2), (69, 2), (69, 2), (67, 4), (65, 2), (65, 2), (64, 2), (64, 2),
                (62, 2), (62, 2), (60, 4)],
    "frere_jacques": [(60, 2), (62, 2), (64, 2), (60, 2), (60, 2), (62, 2), (64, 2), (60, 2), (64, 2), (65, 2),
                      (67, 4), (64, 2), (65, 2), (67, 4)],
    "amazing_grace": [(55, 2), (60, 4), (64, 1), (60, 1), (64, 4), (62, 2), (60, 4), (57, 2), (55, 4), (R, 2),
                      (55, 2), (60, 4), (64, 1), (60, 1), (64, 4), (62, 2), (67, 6)],
    "greensleeves": [(57, 2), (60, 4), (62, 2), (64, 3), (65, 1), (64, 2), (62, 4), (59, 2), (55, 3), (57, 1),
                     (59, 2), (60, 4), (57, 2), (57, 3), (56, 1), (57, 2), (59, 4), (56, 2), (52, 4)],
    "fur_elise": [(76, 1), (75, 1), (76, 1), (75, 1), (76, 1), (71, 1), (74, 1), (72, 1), (69, 3), (R, 1), (60, 1),
                  (64, 1), (69, 1), (71, 3), (R, 1), (64, 1), (68, 1), (71, 1), (72, 3)],
    # synthetic stress tests
    "scale_up_down": [(m, 2) for m in (60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60)],
    "repeated_notes": [(60, 2)] * 6 + [(72, 4)] + [(60, 2)] * 6,
    "big_leaps": [(m, 2) for m in (48, 84, 50, 82, 52, 80, 55, 77, 60, 72)],
}
CITY_TUNES = ["chicago", "doha", "bangkok"]  # v4 lead lines read off real skylines, for reference
PROMPT = ("photo of a city skyline at dusk, tall glass skyscrapers, clear sky, calm water in the foreground, "
          "sharp focus, high quality")  # = the round-trip prompt (experiments/iter2.py)
NEG = "lowres, blurry, text, watermark, people, close-up"
SKY = {  # Q4: v4's five modes (grey sky -> vivid blue sky) written as sky descriptions
    "aeolian": "heavy overcast grey sky, fog, muted colours",
    "dorian": "hazy pale sky",
    "mixolydian": "soft light blue sky",
    "ionian": "clear blue sky",
    "lydian": "deep vivid saturated blue sky",
}
MODE_PROMPT = "photo of a city skyline in daytime, tall glass skyscrapers, {sky}, calm water in the foreground, sharp focus, high quality"
MODE_TUNES = ["ode_to_joy", "twinkle", "greensleeves", "chicago"]
SEEDS = [0, 1]
# Round 2, after looking at round 1:
#  * "gap2" = gap, but the lowest note is a quarter of the frame tall instead of 12% (a row of short boxes became a pier
#    railing in the water), and the negative prompt asks for no background skyline / pier (ControlNet filled empty sky
#    above low notes with extra buildings, which read back as extra notes).
#  * decoder "ground": keep only buildings that reach the ground line. A building seen only behind another one ends
#    where the front one's roof starts, well above the ground. Uses nothing about the melody.
#  * mode by colour: img2img from a start image whose sky is painted the target saturation (the centre of that mode's
#    band in V4_SKY_SAT), instead of describing the sky in words.
GAP2_MIN_H = 0.25
NEG2 = NEG + ", background buildings, distant skyline, pier, fence, railing, bridge"
I2I_PROMPT = "photo of a city skyline in daytime, tall glass skyscrapers, sky, calm water in the foreground, sharp focus, high quality"
I2I_STRENGTH = 0.9  # 0.7 kept the flat start image (grey boxes, no photo); 0.9 lets SD paint a photo
PAINT = f"paint{int(I2I_STRENGTH * 100)}"
GROUND_TOL = 0.06  # fraction of the frame height


def melodies():
    out = {}
    for k, seq in TUNES.items():
        notes, t = [], 0
        for i, (m, d) in enumerate(seq):
            if m is not None:
                notes.append(dict(midi=m, onset=t, dur=d, layer=1 + i % 2))
            t += d
        out[k] = (notes, t)
    for c in CITY_TUNES:
        ns = [n for n in json.load(open(C.OUT / "iter2" / f"{c}_v4_notes.json"))["notes"] if n.get("role") == "lead"]
        out[f"{c}_v4"] = ([dict(midi=n["midi"], onset=n["onset"], dur=n["dur"], layer=2) for n in ns],
                          max(n["onset"] + n["dur"] for n in ns))
    return out


# ---------------------------------------------------------------- encodings
def boxes(notes, steps, enc):
    """Each note as a building: (x0, x1, height_px, grey). Height from the melody's own range (lowest note = MIN_H,
    highest = MAX_H of the frame), as in notebook 03."""
    lo, hi = min(n["midi"] for n in notes), max(n["midi"] for n in notes)
    if enc == "base":
        return [(x0, x1, h, C.GREY[l]) for x0, x1, h, l, _ in C.note_boxes(notes, steps, lo, hi)]
    px = C.CW / steps
    gap = min(10, max(5, 0.25 * px))
    mn = min_h(enc)
    return [(n["onset"] * px + gap / 2, (n["onset"] + n["dur"]) * px - gap / 2,
             (mn + (C.MAX_H - mn) * (n["midi"] - lo) / max(hi - lo, 1)) * C.CH, 200) for n in notes]


def min_h(enc):
    return GAP2_MIN_H if enc == "gap2" else C.MIN_H


def silhouette(notes, steps, enc):
    img = np.zeros((C.CH, C.CW), np.uint8)
    for x0, x1, h, g in sorted(boxes(notes, steps, enc), key=lambda b: b[3]):
        img[int(C.BASE * C.CH - h):int(C.BASE * C.CH), int(x0):int(np.ceil(x1))] = g
    return img


def cases():
    M = melodies()
    out = {}
    for k in M:
        for enc in ("base", "gap", "gap2"):
            for sd in SEEDS:
                out[f"{k}__{enc}__s{sd}"] = dict(mel=k, enc=enc, seed=sd, prompt=PROMPT, mode=None,
                                                 neg=NEG2 if enc == "gap2" else NEG, i2i=None)
    for k in MODE_TUNES:
        mk = k if k in M else f"{k}_v4"
        for j, (mode, sky) in enumerate(SKY.items()):
            out[f"{mk}__gap__{mode}"] = dict(mel=mk, enc="gap", seed=0, prompt=MODE_PROMPT.format(sky=sky), mode=mode,
                                             neg=NEG, i2i=None)
            sat = C.V4_SKY_SAT[0] + j * (C.V4_SKY_SAT[1] - C.V4_SKY_SAT[0]) / (len(SKY) - 1)
            out[f"{mk}__gap2__{PAINT}_{mode}"] = dict(mel=mk, enc="gap2", seed=0, prompt=I2I_PROMPT, mode=mode,
                                                    neg=NEG2, i2i=sat)
    return M, out


def start_image(notes, steps, enc, sat):
    """img2img start: sky painted blue at the target HSV saturation, buildings mid-grey, water at the bottom."""
    sil = silhouette(notes, steps, enc) > 0
    hsv = np.zeros((C.CH, C.CW, 3), np.uint8)
    hsv[...] = (int(210 / 360 * 255), int(sat * 255), int(0.85 * 255))
    hsv[sil] = (0, 0, 110)
    hsv[int(C.BASE * C.CH):] = (int(200 / 360 * 255), 120, 150)
    return Image.fromarray(hsv, "HSV").convert("RGB")


# ---------------------------------------------------------------- generation + SAM3 (cached)
def generate(M, todo):
    todo = {k: c for k, c in todo.items() if not (OUT / f"{k}.png").exists()}
    if not todo:
        return
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    def make(dtype):
        cn = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=dtype)
        p = StableDiffusionControlNetPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cn, torch_dtype=dtype, variant="fp16",
            safety_checker=None, requires_safety_checker=False).to(C.DEVICE)
        p.scheduler = UniPCMultistepScheduler.from_config(p.scheduler.config)
        p.set_progress_bar_config(disable=True)
        return p

    from diffusers import StableDiffusionControlNetImg2ImgPipeline

    dtype = torch.float16 if C.DEVICE in ("cuda", "mps") else torch.float32
    pipe = make(dtype)
    for i, (k, c) in enumerate(todo.items(), 1):
        notes, steps = M[c["mel"]]
        ctrl = C.control_from_silhouette(silhouette(notes, steps, c["enc"]))
        cimg = Image.fromarray(np.stack([ctrl] * 3, -1))
        t0 = time.time()
        while True:
            g = torch.Generator("cpu").manual_seed(c["seed"])
            kw = dict(negative_prompt=c["neg"], num_inference_steps=25, guidance_scale=7.5,
                      controlnet_conditioning_scale=1.0, width=C.CW, height=C.CH, generator=g)
            if c["i2i"] is None:
                im = pipe(c["prompt"], image=cimg, **kw).images[0]
            else:
                i2i = StableDiffusionControlNetImg2ImgPipeline(**pipe.components)
                i2i.set_progress_bar_config(disable=True)
                im = i2i(c["prompt"], image=start_image(notes, steps, c["enc"], c["i2i"]), control_image=cimg,
                         strength=I2I_STRENGTH, **kw).images[0]
            if np.asarray(im).mean() > 3 or dtype == torch.float32:
                break
            print("  fp16 gave a black image; switching to fp32")
            del pipe
            C.free()
            dtype = torch.float32
            pipe = make(dtype)
        im.save(OUT / f"{k}.png")
        print(f"  gen {i}/{len(todo)} {k} ({time.time() - t0:.1f}s)", flush=True)
    del pipe
    C.free()


def segment(todo):
    todo = [k for k in todo if not (OUT / f"{k}.npz").exists()]
    if not todo:
        return
    proc, sam = C.load_sam3()
    for i, k in enumerate(todo, 1):
        np.savez_compressed(OUT / f"{k}.npz", **C.run_sam3(proc, sam, Image.open(OUT / f"{k}.png").convert("RGB")))
        print(f"  sam3 {i}/{len(todo)} {k}", flush=True)
    del proc, sam
    C.free()


# ---------------------------------------------------------------- read back
def decode(k, notes, steps, enc, ground=False):
    """Generated image -> buildings (same cleanup as the forward pipeline) -> one note per building, left to right.
    Pitch from rooftop height above the silhouette's ground line, using the melody's range (lowest/highest note):
    the image keeps the shape of the tune, so its key/register has to travel with it as two numbers."""
    z = np.load(OUT / f"{k}.npz")
    kept = C.select_buildings(z["masks"], z["scores"], None, top_cut=0.85, dedupe="contain")[0] if len(z["masks"]) else []
    if ground:
        kept = [b for b in kept if b["bottom"] >= (C.BASE - GROUND_TOL) * C.CH]
    lo, hi = min(n["midi"] for n in notes), max(n["midi"] for n in notes)
    px = C.CW / steps
    mn = min_h(enc)
    out = []
    for b in sorted(kept, key=lambda b: b["x0"]):
        lvl = ((C.BASE * C.CH - b["top"]) / C.CH - mn) / (C.MAX_H - mn)
        out.append(dict(midi=lo + lvl * (hi - lo), level=float(lvl), x0=b["x0"], x1=b["x1"],
                        onset=b["x0"] / px, dur=(b["x1"] - b["x0"]) / px, mask=b["i"]))
    return out, kept, z["masks"]


def envelope(spans):
    return C.envelope_from_spans([(x0 / C.CW, x1 / C.CW, float(np.clip(l, 0, 1))) for x0, x1, l in spans])


def score(notes, steps, enc, dec):
    lo, hi = min(n["midi"] for n in notes), max(n["midi"] for n in notes)
    B = boxes(notes, steps, enc)
    ins = [((x0 + x1) / 2, (x1 - x0) / 2, n["midi"]) for (x0, x1, _, _), n in zip(B, notes)]
    used, err = set(), []
    for c, half, m in ins:  # greedy: nearest unused building whose centre lies within the note's own span
        cand = [(abs((d["x0"] + d["x1"]) / 2 - c), j) for j, d in enumerate(dec)
                if j not in used and abs((d["x0"] + d["x1"]) / 2 - c) <= max(half, 0.02 * C.CW)]
        if cand:
            j = min(cand)[1]
            used.add(j)
            err.append(dec[j]["midi"] - m)
    err = np.array(err)
    n_in = len(notes)
    return dict(
        n_in=n_in, n_out=len(dec), recall=len(err) / n_in, precision=len(err) / max(len(dec), 1),
        pitch_exact=float((np.abs(np.round(err)) == 0).sum() / n_in),  # of ALL input notes, found and right pitch
        pitch_within1=float((np.abs(err) <= 1.5).sum() / n_in),
        pitch_mae=float(np.abs(err).mean()) if len(err) else None, range=hi - lo,
        env=envelope([(d["x0"], d["x1"], d["level"]) for d in dec]),
        env_in=envelope([(x0, x1, (n["midi"] - lo) / max(hi - lo, 1)) for (x0, x1, _, _), n in zip(B, notes)]))


DECODERS = ("raw", "ground")
KEYS = ("corr_own", "top1", "recall", "precision", "pitch_exact", "pitch_within1", "pitch_mae")


def main():
    M, CS = cases()
    print(f"{len(M)} melodies, {len(CS)} images")
    generate(M, CS)
    segment(CS)
    res = {}  # (image key, decoder) -> result
    for k, c in CS.items():
        notes, steps = M[c["mel"]]
        for dn in DECODERS:
            dec, kept, masks = decode(k, notes, steps, c["enc"], ground=dn == "ground")
            r = score(notes, steps, c["enc"], dec)
            if c["mode"] and dn == "raw":
                img = Image.open(OUT / f"{k}.png").convert("RGB")
                sat = C.sky_saturation(img, kept, masks, C.CH, C.CW)
                names = C.V4_SKY_MODES
                idx = int(np.clip(round((sat - C.V4_SKY_SAT[0]) / (C.V4_SKY_SAT[1] - C.V4_SKY_SAT[0]) * (len(names) - 1)),
                                  0, len(names) - 1))
                r.update(sky_sat=sat, mode_out=names[idx], mode_err=idx - names.index(c["mode"]))
            res[k, dn] = dict(c, key=k, decoder=dn, **r, decoded=dec)

    # Q2 identification: which melody's input envelope is closest to the read-back one (same encoding/seed/decoder)
    for (k, dn), r in res.items():
        if r["mode"]:
            continue
        pool = {j: q["env_in"] for (j, d2), q in res.items()
                if d2 == dn and q["enc"] == r["enc"] and q["seed"] == r["seed"] and not q["mode"]}
        cr = {j: C.envelope_corr(r["env"], e) for j, e in pool.items()}
        r["corr_own"], r["top1"] = cr[k], max(cr, key=cr.get) == k

    # ---------------- summary
    summ = {}
    for enc in ("base", "gap", "gap2"):
        for dn in DECODERS:
            rows = [r for (_, d2), r in res.items() if d2 == dn and r["enc"] == enc and not r["mode"]]
            f = lambda key, rr: float(np.mean([r[key] for r in rr if r[key] is not None]))
            s = summ[f"{enc}/{dn}"] = {key: f(key, rows) for key in KEYS}
            s["per_melody"] = {m: {key: f(key, [r for r in rows if r["mel"] == m]) for key in KEYS[:-1]} for m in M}
    print(f"\n{'encoding/decoder':16s} {'contour r':>9s} {'which tune':>10s} {'notes found':>11s} {'precision':>9s} "
          f"{'pitch exact':>11s} {'±1':>5s} {'MAE st':>7s}")
    for name, s in summ.items():
        print(f"{name:16s} {s['corr_own']:>9.2f} {s['top1']:>10.0%} {s['recall']:>11.0%} {s['precision']:>9.0%} "
              f"{s['pitch_exact']:>11.0%} {s['pitch_within1']:>5.0%} {s['pitch_mae']:>7.2f}")
    print(f"(which tune: {len(M)}-way, chance {1 / len(M):.0%}; pitch exact = share of all input notes found with the right "
          "semitone; precision = share of read-back buildings that are real notes)")
    print("\nper melody (mean of 2 seeds): contour r / notes found / pitch exact")
    for m in M:
        print(f"  {m:16s}" + "   ".join(f"{n} {summ[n]['per_melody'][m]['corr_own']:5.2f} {summ[n]['per_melody'][m]['recall']:4.0%} "
                                         f"{summ[n]['per_melody'][m]['pitch_exact']:4.0%}" for n in ("base/raw", "gap/raw", "gap2/ground")))
    for how, enc in (("sky described in the prompt", "gap"), ("sky painted into an img2img start image", "gap2")):
        mrows = [r for (_, dn), r in res.items() if dn == "raw" and r["mode"] and r["enc"] == enc]
        sat = {m: [float(r["sky_sat"]) for r in mrows if r["mode"] == m] for m in SKY}
        order = [list(SKY).index(r["mode"]) for r in mrows]
        rho = float(__import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(order, [r["sky_sat"] for r in mrows])[0])
        summ[f"mode/{enc}"] = dict(how=how, exact=float(np.mean([r["mode_err"] == 0 for r in mrows])),
                                   within1=float(np.mean([abs(r["mode_err"]) <= 1 for r in mrows])), spearman=rho, sat_by_mode=sat)
        s = summ[f"mode/{enc}"]
        print(f"\nQ4 mode, {how}: exact {s['exact']:.0%}, within one mode {s['within1']:.0%}, rank correlation {rho:.2f}")
        for m, v in sat.items():
            print(f"  {m:11s} sky saturation {np.round(v, 2)} -> {[r['mode_out'] for r in mrows if r['mode'] == m]}")
    C.save_json(OUT / "m2s_results.json", dict(summary=summ, results={f"{k}|{dn}": {a: b for a, b in r.items() if a not in ("env", "env_in")}
                                                                      for (k, dn), r in res.items()}))
    figures(M, res)
    for (k, dn), r in res.items():  # decoded melodies as audio (seed 0, gap2 + ground decoder), next to the original
        if r["seed"] == 0 and not r["mode"] and r["enc"] == "gap2" and dn == "ground":
            ns = [dict(midi=int(round(d["midi"])), onset=int(round(d["onset"])), dur=max(1, int(round(d["dur"]))),
                       kind="lead", vel=90, xc=C.CW / 2, layer=2) for d in r["decoded"]]
            if ns:
                C.save_wav(OUT / f"{r['mel']}_decoded.wav", C.render_notes(ns, C.CW))
            C.save_wav(OUT / f"{r['mel']}_input.wav", C.render_notes(
                [dict(n, kind="lead", vel=90, xc=C.CW / 2) for n in M[r["mel"]][0]], C.CW))
    print("wrote", OUT)


def roll(ax, notes, dec, steps, title):
    for n in notes:
        ax.add_patch(plt.Rectangle((n["onset"], n["midi"] - .4), n["dur"], .8, color="#1d3557", alpha=.35, lw=0))
    for d in dec:
        ax.add_patch(plt.Rectangle((d["onset"], d["midi"] - .4), d["dur"], .8, fill=False, ec="#e4572e", lw=1.4))
    ms = [n["midi"] for n in notes]
    ax.set_xlim(0, steps)
    ax.set_ylim(min(ms) - 3, max(ms) + 3)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])


def overlay(k, r):
    im = np.asarray(Image.open(OUT / f"{k}.png").convert("RGB")).astype(float)
    masks = np.load(OUT / f"{k}.npz")["masks"]
    rng = np.random.default_rng(1)
    for d in r["decoded"]:
        im[masks[d["mask"]]] = .45 * im[masks[d["mask"]]] + .55 * rng.integers(40, 255, 3)
    return im.astype(np.uint8)


def figures(M, res):
    mels = list(M)
    fig, ax = plt.subplots(len(mels), 5, figsize=(26, 2.6 * len(mels)), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.3]))
    for i, m in enumerate(mels):
        notes, steps = M[m]
        rb, rg = res[f"{m}__base__s0", "raw"], res[f"{m}__gap2__s0", "ground"]
        ax[i, 0].imshow(silhouette(notes, steps, "gap2"), cmap="gray")
        ax[i, 0].set_title(f"{m}: melody as silhouette (gap2)", fontsize=9)
        ax[i, 1].imshow(Image.open(OUT / f"{m}__gap2__s0.png"))
        ax[i, 1].set_title("ControlNet output", fontsize=9)
        ax[i, 2].imshow(overlay(f"{m}__gap2__s0", rg))
        ax[i, 2].set_title(f"read back (SAM3, on the ground line): {rg['n_out']} buildings for {rg['n_in']} notes", fontsize=9)
        ax[i, 3].imshow(Image.open(OUT / f"{m}__base__s0.png"))
        ax[i, 3].set_title(f"notebook-03 encoding: {rb['n_out']} buildings, contour r {rb['corr_own']:.2f}", fontsize=9)
        roll(ax[i, 4], notes, rg["decoded"], steps,
             f"input (blue) vs read back (orange)  contour r {rg['corr_own']:.2f}, pitch exact {rg['pitch_exact']:.0%}")
        for a in ax[i, :4]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_m2s_tunes.png", dpi=80)
    plt.close(fig)

    mk = [m if m in M else f"{m}_v4" for m in MODE_TUNES]
    for enc, tag, fn in (("gap", "{mode}", "fig_m2s_modes_prompt.png"), ("gap2", PAINT + "_{mode}", "fig_m2s_modes_paint.png")):
        fig, ax = plt.subplots(len(mk), len(SKY), figsize=(4.2 * len(SKY), 2.5 * len(mk)))
        for i, m in enumerate(mk):
            for j, mode in enumerate(SKY):
                k = f"{m}__{enc}__{tag.format(mode=mode)}"
                r = res[k, "raw"]
                ax[i, j].imshow(Image.open(OUT / f"{k}.png"))
                ax[i, j].set_title(f"asked {mode} -> sky sat {r['sky_sat']:.2f} -> {r['mode_out']}", fontsize=9,
                                   color="#26734a" if r["mode_err"] == 0 else "#b00020")
                ax[i, j].axis("off")
        fig.tight_layout()
        fig.savefig(OUT / fn, dpi=80)
        plt.close(fig)


# ---------------------------------------------------------------- fresh test (Dec 5)
# The gap2 encoding and the ground-line decoder were chosen after looking at round 1 on the 12 melodies above, so
# their scores there are design-set scores. These 11 public-domain tunes were typed in after that and run once with
# everything frozen (encoding, prompt, negative prompt, decoder, seeds). Nothing was changed after seeing them.
FRESH = {
    "mary_lamb": [(64, 2), (62, 2), (60, 2), (62, 2), (64, 2), (64, 2), (64, 4), (62, 2), (62, 2), (62, 4), (64, 2),
                  (67, 2), (67, 4), (64, 2), (62, 2), (60, 2), (62, 2), (64, 2), (64, 2), (64, 2), (64, 2), (62, 2),
                  (62, 2), (64, 2), (62, 2), (60, 8)],
    "row_your_boat": [(60, 3), (60, 3), (60, 2), (62, 1), (64, 3), (64, 2), (62, 1), (64, 2), (65, 1), (67, 6)],
    "london_bridge": [(67, 3), (69, 1), (67, 2), (65, 2), (64, 2), (65, 2), (67, 4), (62, 2), (64, 2), (65, 4), (64, 2),
                      (65, 2), (67, 4)],
    "jingle_bells": [(64, 2), (64, 2), (64, 4), (64, 2), (64, 2), (64, 4), (64, 2), (67, 2), (60, 3), (62, 1), (64, 8),
                     (65, 2), (65, 2), (65, 3), (65, 1), (65, 2), (64, 2), (64, 2), (64, 1), (64, 1), (64, 2), (62, 2),
                     (62, 2), (64, 2), (62, 4), (67, 4)],
    "hot_cross_buns": [(64, 2), (62, 2), (60, 4), (64, 2), (62, 2), (60, 4)] + [(60, 1)] * 4 + [(62, 1)] * 4
                      + [(64, 2), (62, 2), (60, 4)],
    "brahms_lullaby": [(64, 1), (64, 1), (67, 6), (64, 1), (64, 1), (67, 6), (64, 1), (67, 1), (72, 4), (71, 4),
                       (69, 4), (69, 2), (67, 4)],
    "swan_lake": [(66, 6), (59, 1), (61, 1), (62, 1), (64, 1), (66, 4), (62, 2), (66, 4), (62, 2), (66, 4), (59, 2),
                  (62, 2), (59, 2), (55, 2), (62, 2), (59, 8)],
    "beethoven_5": [(67, 1), (67, 1), (67, 1), (63, 6), (R, 1), (65, 1), (65, 1), (65, 1), (62, 8)],
    "auld_lang_syne": [(60, 2), (65, 3), (65, 1), (65, 2), (69, 2), (67, 3), (65, 1), (67, 2), (69, 2), (65, 3),
                       (65, 1), (69, 2), (72, 2), (74, 6)],
    "minuet_in_g": [(74, 2), (67, 1), (69, 1), (71, 1), (72, 1), (74, 2), (67, 2), (67, 2), (76, 2), (72, 1), (74, 1),
                    (76, 1), (78, 1), (79, 2), (67, 2), (67, 2)],
    "oh_susanna": [(60, 1), (62, 1), (64, 2), (67, 2), (67, 3), (69, 1), (67, 2), (64, 2), (60, 3), (62, 1), (64, 2),
                   (64, 2), (62, 2), (60, 2), (62, 6)],
}


def to_notes(seq):
    notes, t = [], 0
    for i, (m, d) in enumerate(seq):
        if m is not None:
            notes.append(dict(midi=m, onset=t, dur=d, layer=1 + i % 2))
        t += d
    return notes, t


def fresh():
    M = {k: to_notes(v) for k, v in FRESH.items()}
    CS = {f"fresh_{k}__gap2__s{sd}": dict(mel=k, enc="gap2", seed=sd, prompt=PROMPT, mode=None, neg=NEG2, i2i=None)
          for k in M for sd in SEEDS}
    print(f"fresh test: {len(M)} melodies, {len(CS)} images (gap2 encoding, ground-line decoder, frozen)")
    generate(M, CS)
    segment(CS)
    design = melodies()
    pool_in = {}  # every melody's input envelope under gap2: the 11 fresh ones + the 12 design-set ones
    for k, (n, s) in list(M.items()) + list(design.items()):
        pool_in[k] = score(n, s, "gap2", [])["env_in"]
    res = {}
    for k, c in CS.items():
        notes, steps = M[c["mel"]]
        dec, _, _ = decode(k, notes, steps, "gap2", ground=True)
        r = score(notes, steps, "gap2", dec)
        cr = {j: C.envelope_corr(r["env"], e) for j, e in pool_in.items()}
        crf = {j: v for j, v in cr.items() if j in M}
        r.update(corr_own=cr[c["mel"]], top1=max(crf, key=crf.get) == c["mel"], top1_all=max(cr, key=cr.get) == c["mel"],
                 best_other=max((j for j in cr if j != c["mel"]), key=cr.get))
        res[k] = dict(c, **r, decoded=dec)
    f = lambda key: float(np.mean([r[key] for r in res.values() if r[key] is not None]))
    summ = {key: f(key) for key in KEYS + ("top1_all",)}
    print(f"\n{'':22s} {'contour r':>9s} {'which tune':>10s} {'of 23':>6s} {'notes found':>11s} {'precision':>9s} "
          f"{'pitch exact':>11s} {'±1':>5s} {'MAE st':>7s}")
    print(f"{'fresh tunes (frozen)':22s} {summ['corr_own']:>9.2f} {summ['top1']:>10.0%} {summ['top1_all']:>6.0%} "
          f"{summ['recall']:>11.0%} {summ['precision']:>9.0%} {summ['pitch_exact']:>11.0%} {summ['pitch_within1']:>5.0%} "
          f"{summ['pitch_mae']:>7.2f}")
    print(f"(which tune: 11-way among the fresh tunes, chance 9%; of 23: among fresh + design-set tunes, chance 4%)")
    print("\nper melody (seed 0 | seed 1): contour r, notes found, pitch exact; wrong guesses in brackets")
    for m in M:
        rs = [res[f"fresh_{m}__gap2__s{sd}"] for sd in SEEDS]
        print(f"  {m:15s} " + " | ".join(f"{r['corr_own']:5.2f} {r['recall']:4.0%} {r['pitch_exact']:4.0%}"
                                         + ("" if r["top1_all"] else f" [{r['best_other']}]") for r in rs))
    C.save_json(OUT / "m2s_fresh_results.json", dict(summary=summ, results={k: {a: b for a, b in r.items() if a not in ("env", "env_in")}
                                                                            for k, r in res.items()}))
    fig, ax = plt.subplots(len(M), 4, figsize=(21, 2.6 * len(M)), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.3]))
    for i, m in enumerate(M):
        notes, steps = M[m]
        k = f"fresh_{m}__gap2__s0"
        r = res[k]
        ax[i, 0].imshow(silhouette(notes, steps, "gap2"), cmap="gray")
        ax[i, 0].set_title(f"{m}: melody as silhouette", fontsize=9)
        ax[i, 1].imshow(Image.open(OUT / f"{k}.png"))
        ax[i, 1].set_title("ControlNet output", fontsize=9)
        ax[i, 2].imshow(overlay(k, r))
        ax[i, 2].set_title(f"read back: {r['n_out']} buildings for {r['n_in']} notes", fontsize=9)
        roll(ax[i, 3], notes, r["decoded"], steps,
             f"input (blue) vs read back (orange)  contour r {r['corr_own']:.2f}, pitch exact {r['pitch_exact']:.0%}")
        for a in ax[i, :3]:
            a.axis("off")
        ns = [dict(midi=int(round(d["midi"])), onset=int(round(d["onset"])), dur=max(1, int(round(d["dur"]))),
                   kind="lead", vel=90, xc=C.CW / 2, layer=2) for d in r["decoded"]]
        if ns:
            C.save_wav(OUT / f"fresh_{m}_decoded.wav", C.render_notes(ns, C.CW))
        C.save_wav(OUT / f"fresh_{m}_input.wav", C.render_notes([dict(n, kind="lead", vel=90, xc=C.CW / 2) for n in notes], C.CW))
    fig.tight_layout()
    fig.savefig(OUT / "fig_m2s_fresh.png", dpi=80)
    plt.close(fig)
    print("wrote", OUT / "fig_m2s_fresh.png")


if __name__ == "__main__":
    fresh() if "--fresh" in sys.argv[1:] else main()
