"""Shared skyline <-> melody code (logic from notebooks 01-03, plus the iteration-2 changes).

Iteration-2 changes, both opt-in so the notebook-02 behaviour stays reproducible:
  * select_buildings(dedupe="contain"): resolves masks nested inside another mask. If 2+ inner masks
    reach the skyline they are separate buildings, so the outer "group" mask is dropped; otherwise the
    inner masks are pieces of one building (e.g. a tower cut in half) and are dropped.
  * depth_layers(mode="adaptive"): picks how many depth layers (1-3) the depth map can actually
    tell apart and puts the boundaries at natural breaks, instead of always splitting into tertiles.
"""
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import wavfile

ROOT = Path(os.environ.get("SKYLINE_ROOT", Path(__file__).resolve().parents[1]))
DATA, OUT = ROOT / "data", ROOT / "outputs"
os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# ---------------------------------------------------------------- musical design (= notebook 02)
BPM = 120
STEP_S = 60 / BPM / 2  # one grid step = an 8th note
N_STEPS = 96  # image width maps to this many steps
PENT = [0, 2, 4, 7, 9]  # major pentatonic
SCALE = [48 + 12 * o + s for o in range(3) for s in PENT] + [84]  # C3 .. C6
DUR_STEPS = np.array([1, 2, 4])  # narrow / medium / wide building
SR = 32000
LAYERS = {  # 0 = far, 2 = near
    0: dict(name="far", vel=60, color="#4c78a8", program=48),
    1: dict(name="mid", vel=80, color="#f2a541", program=11),
    2: dict(name="near", vel=100, color="#e4572e", program=0),
}
MIN_AREA_FRAC = 0.0008
TOP_CUT = 0.80
NMS_IOU = 0.7
CONTAIN_THR = 0.8  # a mask is "inside" another when >= 80% of its pixels are
REACH_TOP = 0.25  # an inner mask "reaches the skyline" if its top is within 25% of the outer mask's height

# ---------------------------------------------------------------- images and models
MAX_SIDE = 1536


def load_image(path):
    im = Image.open(path).convert("RGB")
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return im


HELDOUT = DATA / "heldout"  # photos never used to tune any setting (see data/heldout/CREDITS.md)
HELDOUT2 = DATA / "heldout2"  # fresh test set added after the iteration-3 fixes were chosen using HELDOUT


def city_paths(split="all"):
    """{city: photo path}. split = "tune" (data/*, the photos every setting was tuned on), "heldout", "heldout2"
    or "all"."""
    dirs = {"tune": [DATA], "heldout": [HELDOUT], "heldout2": [HELDOUT2], "all": [DATA, HELDOUT, HELDOUT2]}[split]
    return {p.stem: p for d in dirs if d.exists() for p in sorted(d.iterdir())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


CITY_NAMES = {"buenosaires": "Buenos Aires", "hongkong": "Hong Kong", "kualalumpur": "Kuala Lumpur", "panama": "Panama City"}


def city_name(city):
    return CITY_NAMES.get(city, city.title())


def city_images(split="all"):
    return {k: load_image(p) for k, p in city_paths(split).items()}


def free():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()


def load_depth():
    from transformers import pipeline

    return pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Large-hf", device=DEVICE)


def run_depth(pipe, im):
    d = pipe(im)["predicted_depth"].squeeze().float().cpu().numpy()
    d = np.array(Image.fromarray(d).resize(im.size, Image.BILINEAR))
    return (d - d.min()) / (d.max() - d.min() + 1e-8)  # relative inverse depth, 1 = closest


def run_depth_tta(pipe, im):
    """Depth under 3 views of the same photo (original, mirrored, 75% size), each mapped back onto the
    original pixels. How much the views disagree on a building is our estimate of depth uncertainty."""
    views = [run_depth(pipe, im)]
    views.append(run_depth(pipe, im.transpose(Image.FLIP_LEFT_RIGHT))[:, ::-1])
    small = im.resize((round(im.width * .75), round(im.height * .75)), Image.LANCZOS)
    views.append(np.array(Image.fromarray(run_depth(pipe, small)).resize(im.size, Image.BILINEAR)))
    return np.stack(views).astype(np.float32)


def add_depth_uncertainty(kept, masks, depth_views):
    """b['depth_unc'] = spread (std) of the building's median depth across the TTA views."""
    for b in kept:
        meds = [np.median(v[masks[b["i"]]]) for v in depth_views]
        b["depth_unc"] = float(np.std(meds))
    return kept


def load_sam3():
    from transformers import Sam3Model, Sam3Processor

    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3").to(DEVICE).eval()
    return processor, model


def run_sam3(processor, model, im, prompt="building", thr=0.5):
    inputs = processor(images=im, text=prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)
    res = processor.post_process_instance_segmentation(
        outputs, threshold=thr, mask_threshold=0.5, target_sizes=inputs.get("original_sizes").tolist()
    )[0]
    return dict(
        masks=res["masks"].cpu().numpy().astype(bool),
        boxes=res["boxes"].float().cpu().numpy(),
        scores=res["scores"].float().cpu().numpy(),
    )


# ---------------------------------------------------------------- building selection
def building_features(masks, scores, depth):
    N, H, W = masks.shape
    feats = []
    for i in range(N):
        ys, xs = np.nonzero(masks[i])
        if len(ys) == 0:
            continue
        dv = depth[masks[i]] if depth is not None else np.zeros(1)
        q25, q50, q75 = np.percentile(dv, [25, 50, 75])
        feats.append(dict(
            i=i, area=len(ys), top=float(np.percentile(ys, 1)), bottom=float(np.percentile(ys, 99)),
            x0=float(np.percentile(xs, 2)), x1=float(np.percentile(xs, 98)), score=float(scores[i]),
            depth=float(q50), depth_iqr=float(q75 - q25), reason=None,
        ))
    return feats


def _x_overlap(a, b):
    return not (a["x1"] < b["x0"] or a["x0"] > b["x1"])


def select_buildings(masks, scores, depth, top_cut=TOP_CUT, dedupe="iou"):
    """dedupe="iou": notebook 02 behaviour. dedupe="contain": also drop parts / group masks."""
    N, H, W = masks.shape
    feats = building_features(masks, scores, depth)
    for f in feats:
        if f["area"] < MIN_AREA_FRAC * H * W:
            f["reason"] = "speck"
        elif f["top"] / H > top_cut:
            f["reason"] = "foreground"
    kept = []
    for f in sorted((f for f in feats if f["reason"] is None), key=lambda f: -f["score"]):
        dup = False
        for k in kept:
            if not _x_overlap(f, k):
                continue
            inter = np.logical_and(masks[f["i"]], masks[k["i"]]).sum()
            if inter / (f["area"] + k["area"] - inter) > NMS_IOU:
                dup = True
                break
        if dup:
            f["reason"] = "duplicate"
        else:
            kept.append(f)

    if dedupe == "contain":
        parts_of = {k["i"]: [] for k in kept}  # big mask -> smaller masks mostly inside it
        for a in kept:
            for b in kept:
                if a is b or a["area"] >= b["area"] or not _x_overlap(a, b):
                    continue
                inter = np.logical_and(masks[a["i"]], masks[b["i"]]).sum()
                if inter / a["area"] >= CONTAIN_THR:
                    parts_of[b["i"]].append(a)
        drop = {}
        for b in kept:
            parts = parts_of[b["i"]]
            if not parts:
                continue
            # an inner mask is its own building if it reaches the skyline (its top is near the big mask's top);
            # inner masks stacked lower down are pieces of the one building (e.g. SAM3 cutting a tower in half)
            bh = max(b["bottom"] - b["top"], 1)
            towers = [p for p in parts if (p["top"] - b["top"]) / bh <= REACH_TOP]
            if len(towers) >= 2:
                drop[b["i"]] = "group"  # several buildings under one mask: keep the buildings
            else:
                for p in parts:
                    drop.setdefault(p["i"], "part")  # a piece of one building: keep the building
        for f in kept:
            if f["i"] in drop:
                f["reason"] = drop[f["i"]]
        kept = [f for f in kept if f["reason"] is None]

    dropped = [f for f in feats if f["reason"] is not None]
    return sorted(kept, key=lambda f: f["x0"] + f["x1"]), dropped


# ---------------------------------------------------------------- depth layers
def natural_breaks(v, k):
    """Optimal 1-D k-means (Jenks) by brute force over split points; returns labels 0..k-1 (low -> high)."""
    order = np.argsort(v)
    s = v[order]
    n = len(s)
    if k <= 1 or n < 2 * k:
        return np.zeros(n, int)

    def sse(a, b):  # s[a:b]
        x = s[a:b]
        return ((x - x.mean()) ** 2).sum()

    best, cuts = np.inf, None
    if k == 2:
        for i in range(1, n):
            c = sse(0, i) + sse(i, n)
            if c < best:
                best, cuts = c, (i,)
    else:
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                c = sse(0, i) + sse(i, j) + sse(j, n)
                if c < best:
                    best, cuts = c, (i, j)
    lab_sorted = np.zeros(n, int)
    for c in cuts:
        lab_sorted[c:] += 1
    labels = np.empty(n, int)
    labels[order] = lab_sorted
    return labels


LAYER_TAU = 2.0  # one depth layer per LAYER_TAU "noise widths" of depth range


def depth_layers(kept, mode="tertile", tau=LAYER_TAU):
    """Return (layer index per building in {0 far, 1 mid, 2 near}, info dict)."""
    d = np.array([b["depth"] for b in kept])
    if mode == "tertile":  # notebook 02
        dn = (d - d.min()) / (np.ptp(d) + 1e-9)
        return np.digitize(dn, np.quantile(dn, [1 / 3, 2 / 3])), dict(k=3)
    spread = np.percentile(d, 95) - np.percentile(d, 5)  # depth range across buildings
    # how precisely we know one building's depth: disagreement across TTA views if available,
    # else the depth wobble inside the building (an underestimate: buildings come out as flat slabs)
    key = "depth_unc" if "depth_unc" in kept[0] else "depth_iqr"
    noise = float(np.median([b[key] for b in kept]))
    ratio = spread / (noise + 1e-9)
    k_max = int(np.clip(np.floor(ratio / tau), 1, 3))
    # use the most layers whose neighbouring layer centres are > tau wobbles apart (and >= 2 buildings each)
    for k in range(k_max, 0, -1):
        lab = natural_breaks(d, k)
        if k == 1:
            break
        centres = np.array([d[lab == c].mean() for c in range(k)])
        sizes = np.bincount(lab, minlength=k)
        if np.diff(centres).min() > tau * noise and sizes.min() >= 2:
            break
    k = len(np.unique(lab))
    remap = {1: [2], 2: [0, 2], 3: [0, 1, 2]}[k]  # 1 layer = lead only; 2 = far pad + near lead
    return np.array([remap[l] for l in lab]), dict(k=k, spread=float(spread), noise=noise, ratio=float(ratio),
                                                   noise_kind=key)


# ---------------------------------------------------------------- notes (= notebook 02, layers passed in)
def build_notes(kept, H, W, layer):
    top_h = np.array([H - b["top"] for b in kept], float)
    hn = (top_h - top_h.min()) / (np.ptp(top_h) + 1e-9)
    d = np.array([b["depth"] for b in kept])
    dn = (d - d.min()) / (np.ptp(d) + 1e-9)
    w = np.array([b["x1"] - b["x0"] for b in kept])
    dur = DUR_STEPS[np.digitize(w, np.quantile(w, [1 / 3, 2 / 3]))]
    notes = []
    for b, h, dd, l, du in zip(kept, hn, dn, layer, dur):
        idx = int(round(h * (len(SCALE) - 1)))
        xc = (b["x0"] + b["x1"]) / 2
        notes.append(dict(mask=int(b["i"]), x0=b["x0"], x1=b["x1"], xc=xc, top=b["top"], bottom=b["bottom"],
                          height_norm=float(h), depth_norm=float(dd), layer=int(l), idx=idx, midi=SCALE[idx],
                          onset=int(round(xc / W * (N_STEPS - 1))), dur=int(du)))
    for l in LAYERS:
        line = sorted((n for n in notes if n["layer"] == l), key=lambda n: n["xc"])
        last = -1
        for n in line:
            n["onset"] = max(n["onset"], last + 1)
            last = n["onset"]
        for n, nxt in zip(line, line[1:] + [None]):
            if nxt is not None:
                n["dur"] = max(1, min(n["dur"], nxt["onset"] - n["onset"]))
    return sorted(notes, key=lambda n: (n["onset"], n["layer"]))


# ---------------------------------------------------------------- v3 mapping: melody follows the skyline outline
V3_CENTER = 5  # SCALE index of the city's typical rooftop (C4)
V3_STEPS_PER_TYPICAL = 6  # scale steps per "one typical building height" above/below the typical rooftop
V3_MIN_RUN = 0.006  # outline segments narrower than this fraction of the width are absorbed
V3_LEAD_VEL, V3_PEAK_VEL = 70, 45  # lead velocity = 70 + 45 * clip(prominence / 1.5, 0, 1)
V3_TOP_PEAK, V3_OTHER_PEAK = 0.6, 1.0  # prominence for a pause: the city's biggest peak / any other peak
V3_ACC_VEL = {0: 34, 1: 44, 2: 44}  # accompaniment (buildings below the outline), by depth layer


def skyline_runs(kept, masks, H, W, min_run=V3_MIN_RUN):
    """Walk the top edge of the skyline left to right. Returns [owner, x0, x1] segments, where owner is
    the index into `kept` of the building forming the top edge there (-1 = sky gap / rest)."""
    M = masks[[b["i"] for b in kept]]
    has = M.any(1)  # (n, W)
    first = np.where(has, M.argmax(1), H)  # first mask row per building per column
    owner = first.argmin(0)
    owner[first.min(0) >= H] = -1
    runs, x = [], 0
    while x < W:
        x2 = x
        while x2 < W and owner[x2] == owner[x]:
            x2 += 1
        runs.append([int(owner[x]), x, x2])
        x = x2
    # absorb slivers (antennas, mask edges) into the previous segment, then merge equal neighbours
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for j, r in enumerate(runs):
            if r[2] - r[1] < min_run * W:
                k = j - 1 if j > 0 else j + 1
                runs[k][1], runs[k][2] = min(runs[k][1], r[1]), max(runs[k][2], r[2])
                runs.pop(j)
                changed = True
                break
    merged = [runs[0]]
    for r in runs[1:]:
        if r[0] == merged[-1][0]:
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    return merged


def build_notes_v3(kept, masks, H, W, layer):
    """(1) the lead line traces the skyline outline: one note per outline segment, length = segment width,
    sky gaps = rests; buildings hidden below the outline become a quiet accompaniment (instrument by depth).
    (2) landmarks ring: the more a segment pokes above its neighbours, the louder it is; the city's biggest
    peak (and any other big one) gets a held pause (fermata).
    (3) pitch = how far the rooftop sits above/below the city's typical rooftop, in units of a typical
    building's height - not min-max to C3-C6 - so flat cities stay in a narrow range and spiky ones leap."""
    base = float(np.percentile([b["bottom"] for b in kept], 90))  # a robust ground line
    hgt = np.array([max(base - b["top"], 1.0) for b in kept])
    runs = skyline_runs(kept, masks, H, W)
    lead_owners = {r[0] for r in runs if r[0] >= 0}
    typical_top = float(np.median([kept[o]["top"] for o in lead_owners]))
    h_ref = max(base - typical_top, 1.0)  # height of a typical building on the outline

    def pitch_idx(h):
        rel = (h - h_ref) / h_ref  # rooftop above (+) / below (-) the typical rooftop, in typical heights
        return int(np.clip(V3_CENTER + round(V3_STEPS_PER_TYPICAL * rel), 0, len(SCALE) - 1))

    step = lambda x: int(round(x / W * N_STEPS))
    lead, fermatas = [], []  # fermatas: (landmark note, extra steps)
    owners = [r[0] for r in runs]
    for j, (o, x0, x1) in enumerate(runs):
        if o < 0:
            continue
        # nearest building on each side along the outline (sky gaps are skipped, not counted as height 0)
        left = next((owners[k] for k in range(j - 1, -1, -1) if owners[k] >= 0), None)
        right = next((owners[k] for k in range(j + 1, len(runs)) if owners[k] >= 0), None)
        neigh = max([hgt[k] for k in (left, right) if k is not None], default=0.0)
        # how far it pokes above both neighbours AND above the typical rooftop, in typical heights
        prom = min(hgt[o] - neigh, hgt[o] - h_ref) / h_ref
        s0, s1 = step(x0), step(x1)
        b = kept[o]
        idx = pitch_idx(hgt[o])
        lead.append(dict(mask=int(b["i"]), role="lead", kind="lead", layer=2, x0=float(x0), x1=float(x1),
                         xc=(x0 + x1) / 2, top=b["top"], idx=idx, midi=SCALE[idx], onset=s0, dur=max(1, s1 - s0),
                         prominence=float(prom), vel=int(V3_LEAD_VEL + V3_PEAK_VEL * np.clip(prom / 1.5, 0, 1))))
    if lead:
        top = max(lead, key=lambda n: n["prominence"])
        for n in lead:
            p = n["prominence"]
            if p >= V3_OTHER_PEAK or (n is top and p >= V3_TOP_PEAK):
                n["landmark"] = True
                fermatas.append((n, 4 if p >= 1.5 else 2))
    # monophonic lead: no two segments start on the same step
    last = -1
    for n in lead:
        n["onset"] = max(n["onset"], last + 1)
        last = n["onset"]
    for n, nxt in zip(lead, lead[1:] + [None]):
        if nxt is not None:
            n["dur"] = max(1, min(n["dur"], nxt["onset"] - n["onset"]))

    acc = []
    others = [(j, b) for j, b in enumerate(kept) if j not in lead_owners]
    if others:
        w = np.array([b["x1"] - b["x0"] for _, b in others])
        dur = DUR_STEPS[np.digitize(w, np.quantile(w, [1 / 3, 2 / 3]))] if len(w) >= 3 else np.full(len(w), 2)
        for (j, b), du in zip(others, dur):
            l = int(layer[j])
            idx = pitch_idx(hgt[j])
            xc = (b["x0"] + b["x1"]) / 2
            acc.append(dict(mask=int(b["i"]), role="acc", kind="far" if l == 0 else "mid", layer=l, x0=b["x0"],
                            x1=b["x1"], xc=xc, top=b["top"], idx=idx, midi=SCALE[idx], onset=step(xc), dur=int(du),
                            prominence=0.0, vel=V3_ACC_VEL[l]))
        for kind in ("far", "mid"):  # each accompaniment voice is monophonic too
            line = sorted((n for n in acc if n["kind"] == kind), key=lambda n: n["xc"])
            last = -1
            for n in line:
                n["onset"] = max(n["onset"], last + 1)
                last = n["onset"]
            for n, nxt in zip(line, line[1:] + [None]):
                if nxt is not None:
                    n["dur"] = max(1, min(n["dur"], nxt["onset"] - n["onset"]))

    notes = lead + acc
    # insert the pauses, latest first: the landmark is held longer and everything after it shifts later
    for peak, extra in sorted(fermatas, key=lambda f: -(f[0]["onset"] + f[0]["dur"])):
        at = peak["onset"] + peak["dur"]
        for n in notes:
            if n is not peak and n["onset"] >= at:
                n["onset"] += extra
        peak["dur"] += extra
    return sorted(notes, key=lambda n: (n["onset"], n["role"] != "lead"))


# ---------------------------------------------------------------- v4 mapping: phrases, chords, a beat, a mode/tempo per city
# Same outline -> lead line as v3, but arranged as music: (1) phrases that end on a held chord tone, split at sky
# gaps and deep valleys; (2) one chord per bar picked to fit the melody, with a bass line and a soft pad;
# (3) note lengths snapped to musical values in 4/4 (mostly starting on a beat), leaps filled with stepping notes;
# (4) each photo picks its own mode (sky colour) and tempo (how jagged the outline is).
MODES = {  # ordered darkest -> brightest (the usual "brightness of the modes" ordering); intervals from the tonic
    "phrygian": [0, 1, 3, 5, 7, 8, 10], "aeolian": [0, 2, 3, 5, 7, 8, 10], "dorian": [0, 2, 3, 5, 7, 9, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10], "ionian": [0, 2, 4, 5, 7, 9, 11], "lydian": [0, 2, 4, 6, 7, 9, 11]}
V4_SKY_MODES = ["aeolian", "dorian", "mixolydian", "ionian", "lydian"]  # grey sky -> vivid blue sky
V4_SKY_SAT = (0.05, 0.55)  # mean HSV saturation of the sky (pixels above the outline), mapped linearly onto them.
#   Iteration 3: replaces mean photo luminance, which barely varies between daytime photos (0.43-0.69 over the tuning +
#   held-out photos; 7 of 9 held-out cities got mixolydian/ionian); sky saturation spans 0.03 (haze, overcast) - 0.61 (clear blue).
V4_BPM = (70, 80, 76, 126)  # bpm = 70 + 80 * jaggedness (mean height change between segments / typical height)
V4_TONIC = 48  # C3
V4_CENTER = 7  # ladder index of the typical rooftop (C4)
V4_STEPS_PER_TYPICAL = 8  # diatonic steps per typical building height (~ the 6 pentatonic steps of v3)
V4_NOTES_PER_BAR = 3.0  # sets the number of bars: about this many outline segments per bar
V4_DURS = np.array([1, 2, 3, 4, 6, 8])  # allowed lead lengths in 8th notes
V4_VALLEY = 0.65  # a segment lower than this x typical height, below both neighbours, ends a phrase
V4_PHRASE = (3, 10)  # min / max notes per phrase
BAR = 8  # 4/4 in 8th-note steps
V4_LANDMARK_EXTRA = (2, 2)  # extra 8th notes on a landmark (ordinary, very prominent): one beat. Every extra step delays the
#                             rest of the melody, which costs skyline match


def outline_profile(kept, masks, H, W):
    """v3's outline analysis, shared by v4: segments, heights, typical height, prominence per segment."""
    base = float(np.percentile([b["bottom"] for b in kept], 90))
    hgt = np.array([max(base - b["top"], 1.0) for b in kept])
    runs = skyline_runs(kept, masks, H, W)
    owners = [r[0] for r in runs]
    h_ref = max(base - float(np.median([kept[o]["top"] for o in set(owners) if o >= 0])), 1.0)
    segs = []
    for j, (o, x0, x1) in enumerate(runs):
        if o < 0:
            continue
        left = next((owners[k] for k in range(j - 1, -1, -1) if owners[k] >= 0), None)
        right = next((owners[k] for k in range(j + 1, len(runs)) if owners[k] >= 0), None)
        neigh = max([hgt[k] for k in (left, right) if k is not None], default=0.0)
        gap_after = runs[j + 1][2] - runs[j + 1][1] if j + 1 < len(runs) and runs[j + 1][0] < 0 else 0
        gap_before = runs[j - 1][2] - runs[j - 1][1] if j == 1 and runs[0][0] < 0 else 0
        segs.append(dict(owner=o, x0=x0, x1=x1, h=float(hgt[o]), gap_after=gap_after, gap_before=gap_before,
                         prom=float(min(hgt[o] - neigh, hgt[o] - h_ref) / h_ref)))
    return segs, hgt, h_ref


def sky_saturation(img, kept, masks, H, W):
    """Mean HSV saturation of the sky: pixels above the building outline (2% margin). Grey ~0, deep blue ~0.6."""
    hsv = np.asarray(img.convert("HSV"), float)[..., 1] / 255
    if not kept:
        return float(hsv.mean())
    union = np.any(masks[[b["i"] for b in kept]], 0)
    top = np.where(union.any(0), union.argmax(0), int(np.median([b["top"] for b in kept])))
    sky = np.arange(H)[:, None] < top[None, :] - 0.02 * H
    return float(hsv[sky].mean() if sky.sum() > 0.01 * H * W else hsv.mean())


def photo_identity(img, segs, h_ref, sky_sat):
    lum = float((np.asarray(img, float) / 255 @ [.299, .587, .114]).mean())
    h = np.array([s["h"] for s in segs])
    jag = float(np.abs(np.diff(h)).mean() / h_ref) if len(h) > 1 else 0.0
    names = V4_SKY_MODES
    k = int(np.clip(round((sky_sat - V4_SKY_SAT[0]) / (V4_SKY_SAT[1] - V4_SKY_SAT[0]) * (len(names) - 1)),
                    0, len(names) - 1))
    bpm = int(np.clip(round(V4_BPM[0] + V4_BPM[1] * jag), V4_BPM[2], V4_BPM[3]))
    return dict(mode=names[k], bpm=bpm, sky_saturation=sky_sat, luminance=lum, jaggedness=jag)


def _triad(mode, d):
    return {(mode[d] + 0) % 12, mode[(d + 2) % 7] % 12, mode[(d + 4) % 7] % 12}


def build_notes_v4(kept, masks, H, W, layer, img, off=()):
    """off: ingredients to switch off for ablations: "phrase_end", "landmark", "snap", "passing", "beat"."""
    segs, hgt, h_ref = outline_profile(kept, masks, H, W)
    ident = photo_identity(img, segs, h_ref, sky_saturation(img, kept, masks, H, W))
    mode = MODES[ident["mode"]]
    ladder = [V4_TONIC + 12 * o + m for o in range(3) for m in mode] + [V4_TONIC + 36]
    pc = lambda i: (ladder[i] - V4_TONIC) % 12  # pitch class relative to the tonic
    pidx = lambda h: int(np.clip(V4_CENTER + round(V4_STEPS_PER_TYPICAL * (h - h_ref) / h_ref), 0, len(ladder) - 1))

    # landmarks exactly as v3
    if segs:
        top = max(segs, key=lambda s: s["prom"])
        for s in segs:
            s["landmark"] = s["prom"] >= V3_OTHER_PEAK or (s is top and s["prom"] >= V3_TOP_PEAK)

    # ---- phrases: end at sky gaps and deep valleys, then merge short ones / split long ones
    n = len(segs)
    ends = set()
    for i, s in enumerate(segs):
        lower = all(segs[k]["h"] > s["h"] for k in (i - 1, i + 1) if 0 <= k < n)
        if s["gap_after"] > 0 or (lower and s["h"] < V4_VALLEY * h_ref) or i == n - 1:
            ends.add(i)
    bounds = sorted(ends)
    phrases, start = [], 0
    for e in bounds:
        phrases.append(list(range(start, e + 1)))
        start = e + 1
    merged = []
    for p in phrases:  # too short -> join the previous phrase
        if merged and len(p) < V4_PHRASE[0]:
            merged[-1] += p
        else:
            merged.append(p)
    if len(merged) > 1 and len(merged[0]) < V4_PHRASE[0]:
        merged[1] = merged[0] + merged[1]
        merged.pop(0)
    phrases = []
    stack = merged[::-1]
    while stack:  # too long -> split at the lowest note away from the ends
        p = stack.pop()
        if len(p) <= V4_PHRASE[1]:
            phrases.append(p)
            continue
        inner = p[V4_PHRASE[0] - 1:len(p) - V4_PHRASE[0]]
        cut = p.index(min(inner, key=lambda i: segs[i]["h"])) + 1
        stack += [p[cut:], p[:cut]]
    phrase_of = {i: k for k, p in enumerate(phrases) for i in p}
    last_of = {p[-1] for p in phrases}

    # ---- rhythm: walk the outline, snapping each segment's length to a musical value; the error carries forward,
    # so notes stay where their building is (time ~ x) apart from deliberate holds
    n_bars = int(np.clip(round(n / V4_NOTES_PER_BAR), 8, 16))
    sx = lambda x: x / W * n_bars * BAR
    lead, cur = [], 2 * int(round(sx(segs[0]["gap_before"]) / 2)) if segs else 0  # sky at the left edge = a rest
    for i, s in enumerate(segs):
        # closest musical length; landing on an off-beat 8th costs a little, so most notes start on a beat
        cost = np.abs(cur + V4_DURS - sx(s["x1"])) + (0 if "beat" in off else 0.6) * ((cur + V4_DURS) % 2)
        dur = int(V4_DURS[np.argmin(cost)])
        if s.get("landmark") and "landmark" not in off:
            dur = max(dur, 4) + V4_LANDMARK_EXTRA[int(s["prom"] >= 1.5)]  # held: at least a half note, plus a little
        if i in last_of and "phrase_end" not in off:  # phrase end: at least a beat, ending on a beat (on the half bar if within one step)
            end = cur + max(dur, 2)
            end = -(-end // 2) * 2
            end += 2 if end % 4 and abs(end + 2 - (cur + dur)) <= 1 else 0
            dur = int(end - cur)
        b = kept[s["owner"]]
        vel = int(V3_LEAD_VEL + V3_PEAK_VEL * np.clip(s["prom"] / 1.5, 0, 1))
        lead.append(dict(mask=int(b["i"]), role="lead", kind="lead", layer=2, x0=float(s["x0"]), x1=float(s["x1"]),
                         xc=(s["x0"] + s["x1"]) / 2, top=b["top"], idx=pidx(s["h"]), onset=cur, dur=dur,
                         prominence=s["prom"], vel=vel, phrase=phrase_of[i], landmark=bool(s.get("landmark")),
                         phrase_end=i in last_of))
        cur += dur
        if s["gap_after"]:  # sky gap -> a rest of a beat or more (only between phrases it is a full rest)
            cur += 2 * int(round(sx(s["gap_after"]) / 2))
    last = lead[-1]
    last["dur"] += (-cur) % BAR  # finish the piece on a bar line
    cur += (-cur) % BAR
    total = cur

    # ---- chords: one per bar, chosen to fit the melody (strong beats count more)
    degrees = [d for d in range(7) if (mode[(d + 4) % 7] - mode[d]) % 12 == 7]  # triads with a perfect fifth
    nb = total // BAR
    prior = {0: .3, 3: .25, 4: .25, 5: .2}
    phrase_end_bar = {(nn["onset"]) // BAR for nn in lead if nn["phrase_end"]}
    chords, prev = [], None
    for bar in range(nb):
        a, z = bar * BAR, (bar + 1) * BAR
        best, bd = -1e9, 0
        for d in degrees:
            tri = _triad(mode, d)
            sc = prior.get(d, 0.0)
            for nn in lead:
                ov = min(z, nn["onset"] + nn["dur"]) - max(a, nn["onset"])
                if ov > 0 and pc(nn["idx"]) in tri:
                    sc += ov / BAR * (1.5 if nn["onset"] % 4 == 0 and nn["onset"] >= a else 1.0)
            if bar == 0 and d == 0:
                sc += 1.0
            if bar in phrase_end_bar:
                sc += {0: .8, 4: .5}.get(d, 0.0)
            if d == prev:  # keep the harmony moving
                sc -= .6 if len(chords) < 2 or chords[-2] != d else 1.5
            if sc > best:
                best, bd = sc, d
        if bar == nb - 1:
            bd = 0
        chords.append(bd)
        prev = bd
    chord_at = lambda step: _triad(mode, chords[min(step // BAR, nb - 1)])

    # ---- make strong beats, landmarks and phrase ends land on chord tones (a small move on the ladder)
    for nn in lead if "snap" not in off else []:
        tri = chord_at(nn["onset"])
        if nn is last:
            cands = [i for i in range(len(ladder)) if pc(i) == 0 and abs(i - nn["idx"]) <= 4]
        elif nn["landmark"]:  # stays at or above its height
            cands = [i for i in range(len(ladder)) if pc(i) in tri and 0 <= i - nn["idx"] <= 1] or \
                    [i for i in range(len(ladder)) if pc(i) in tri and abs(i - nn["idx"]) <= 1]
        elif nn["phrase_end"]:
            root = mode[chords[nn["onset"] // BAR]] % 12
            near = [i for i in range(len(ladder)) if pc(i) in tri and abs(i - nn["idx"]) <= 1]
            cands = [i for i in near if pc(i) == root] or near
        elif nn["onset"] % 4 == 0:
            cands = [i for i in range(len(ladder)) if pc(i) in tri and abs(i - nn["idx"]) <= 1]
        else:
            cands = []
        if cands and (nn is last or nn["phrase_end"] or pc(nn["idx"]) not in tri):
            nn["idx"] = min(cands, key=lambda i: (abs(i - nn["idx"]), -i))
    for nn in lead:
        nn["midi"] = ladder[nn["idx"]]
        nn["vel"] = min(127, nn["vel"] + (8 if nn["onset"] % BAR == 0 else 4 if nn["onset"] % 4 == 0 else 0))

    # ---- leaps of 4+ steps inside a phrase: walk the last beat of the note before it up/down the scale
    out = []
    for a, b in zip(lead, lead[1:] + [None]):
        out.append(a)
        if b is None or a["phrase_end"] or a["landmark"] or b["onset"] != a["onset"] + a["dur"]:
            continue
        jump = b["idx"] - a["idx"]
        k = min(2, a["dur"] - 2, abs(jump) - 2)
        if abs(jump) >= 4 and k >= 1 and "passing" not in off:
            a["dur"] -= k
            for j in range(k):
                i = b["idx"] - np.sign(jump) * (k - j)
                out.append(dict(a, idx=int(i), midi=ladder[int(i)], onset=a["onset"] + a["dur"] + j, dur=1,
                                vel=a["vel"] - 10, passing=True, landmark=False, phrase_end=False))
    lead = out

    # ---- bass + pad from the chords; hidden buildings as quiet chord tones at their place in time
    acc = []
    busy = lambda bar: sum(1 for nn in lead if bar * BAR <= nn["onset"] < (bar + 1) * BAR) >= 3
    for bar, d in enumerate(chords):
        root = 36 + (V4_TONIC + mode[d]) % 12
        fifth = 36 + (V4_TONIC + mode[(d + 4) % 7]) % 12
        fifth += 12 if fifth < root else 0
        bass = [(0, 4, root), (4, 4, fifth)] if busy(bar) else [(0, 8, root)]
        for o, du, m in bass:
            acc.append(dict(role="bass", kind="bass", layer=0, mask=-1, x0=0., x1=float(W), xc=W / 2, midi=m,
                            idx=-1, onset=bar * BAR + o, dur=du, vel=62, chord=d))
        for p in sorted(_triad(mode, d)):
            m = V4_TONIC + p + (12 if p < 7 else 0)  # voiced between C3+7 (G3) and F#4
            acc.append(dict(role="pad", kind="pad", layer=0, mask=-1, x0=0., x1=float(W), xc=W / 2, midi=m,
                            idx=-1, onset=bar * BAR, dur=BAR, vel=30, chord=d))
    lead_owners = {s["owner"] for s in segs}
    knots_x = [0.0] + [nn["x0"] for nn in lead if not nn.get("passing")] + [float(W)]
    knots_t = [0.0] + [nn["onset"] for nn in lead if not nn.get("passing")] + [float(total)]
    hidden = []
    for j, b in enumerate(kept):
        if j in lead_owners:
            continue
        xc = (b["x0"] + b["x1"]) / 2
        on = min(int(2 * round(np.interp(xc, knots_x, knots_t) / 2)), total - 2)
        tri = chord_at(on)
        i0 = pidx(hgt[j])
        i = min((i for i in range(len(ladder)) if pc(i) in tri), key=lambda i: abs(i - i0))
        l = int(layer[j])
        hidden.append(dict(mask=int(b["i"]), role="acc", kind="far" if l == 0 else "mid", layer=l, x0=b["x0"],
                           x1=b["x1"], xc=xc, top=b["top"], idx=i, midi=ladder[i], onset=on, dur=2,
                           vel=V3_ACC_VEL[l]))
    for kind in ("far", "mid"):
        line = sorted((h for h in hidden if h["kind"] == kind), key=lambda h: h["onset"])
        lastn = -2
        for h in line:
            h["onset"] = max(h["onset"], lastn + 2)
            lastn = h["onset"]
    hidden = [h for h in hidden if h["onset"] + h["dur"] <= total]
    notes = sorted(lead + acc + hidden, key=lambda n: (n["onset"], n["role"] != "lead"))
    meta = dict(ident, step_s=60 / ident["bpm"] / 2, n_bars=nb, n_phrases=len(phrases), total_steps=total,
                chords=chords, ladder=ladder, tonic=V4_TONIC)
    return notes, meta


# ---------------------------------------------------------------- synthesis (= notebook 02, plus a "lead" voice)
def tone(freq, dur_s, kind):
    t = np.arange(int((dur_s + 0.8) * SR)) / SR
    if kind == "lead":  # piano-like, but sustains for as long as the note is held, then releases
        partials = sum(a * np.sin(2 * np.pi * freq * k * t) for k, a in zip((1, 2, 3, 4), (1, .5, .25, .12)))
        env = np.exp(-t * 1.6 / max(dur_s, 0.35)) * np.where(t < dur_s, 1, np.exp(-(t - dur_s) * 8))
        w = partials * env
    elif kind == "near":
        w = sum(a * np.sin(2 * np.pi * freq * k * t) for k, a in zip((1, 2, 3, 4), (1, .5, .25, .12))) * np.exp(-t * 4.5)
    elif kind == "mid":
        w = (np.sin(2 * np.pi * freq * t) + .35 * np.sin(2 * np.pi * freq * 4 * t)) * np.exp(-t * 2.5)
    elif kind == "bass":  # plucked, harmonics so it is audible on laptop speakers
        partials = sum(a * np.sin(2 * np.pi * freq * k * t) for k, a in zip((1, 2, 3, 4), (1, .6, .35, .15)))
        w = partials * np.exp(-t * 1.2 / max(dur_s, .4)) * np.where(t < dur_s, 1, np.exp(-(t - dur_s) * 10)) * .8
    elif kind == "pad":  # soft chord: slow attack, slightly detuned
        env = np.minimum(t / 0.25, 1) * np.where(t < dur_s, 1, np.exp(-(t - dur_s) * 5))
        w = (np.sin(2 * np.pi * freq * t) + np.sin(2 * np.pi * freq * 1.003 * t) + .3 * np.sin(4 * np.pi * freq * t)) * env * .45
    else:
        env = np.minimum(t / 0.15, 1) * np.where(t < dur_s, 1, np.exp(-(t - dur_s) * 6))
        w = (np.sin(2 * np.pi * freq * t) + np.sin(2 * np.pi * freq * 1.004 * t)) * env * .6
    return w.astype(np.float32)


def render_notes(notes, W, step_s=STEP_S):
    STEP_S = step_s  # v4 sets its own tempo per city
    total = max(n["onset"] + n["dur"] for n in notes) * STEP_S + 1.5
    out = np.zeros((int(total * SR), 2), np.float32)
    for n in notes:
        f = 440 * 2 ** ((n["midi"] - 69) / 12)
        kind = n.get("kind", LAYERS[n["layer"]]["name"])
        vel = n.get("vel", LAYERS[n["layer"]]["vel"])
        w = tone(f, n["dur"] * STEP_S, kind) * vel / 127
        pan = n["xc"] / W
        s = int(n["onset"] * STEP_S * SR)
        out[s:s + len(w), 0] += w * np.cos(pan * np.pi / 2)
        out[s:s + len(w), 1] += w * np.sin(pan * np.pi / 2)
    return out / (np.abs(out).max() + 1e-9) * 0.9


def naive_curve(kept, masks, H, W):
    """Baseline (= notebook 02): skyline top edge per pixel column -> continuous MIDI pitch."""
    union = np.any([masks[b["i"]] for b in kept], axis=0)
    top = np.where(union.any(0), union.argmax(0), H)
    h = (H - top).astype(float)
    k = max(3, W // 200)
    h = np.convolve(h, np.ones(k) / k, mode="same")
    hs = np.array([H - b["top"] for b in kept], float)
    hn = np.clip((h - hs.min()) / (np.ptp(hs) + 1e-9), 0, 1)
    return SCALE[0] + hn * (SCALE[-1] - SCALE[0])


def render_naive(midi_cols, total_s):
    t = np.arange(int(total_s * SR)) / SR
    midi = np.interp(t, np.linspace(0, total_s, len(midi_cols)), midi_cols)
    f = 440 * 2 ** ((midi - 69) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    w = (np.sin(ph) + .3 * np.sin(2 * ph)).astype(np.float32) * 0.5
    return np.stack([w, w], 1)


def save_wav(path, x):
    wavfile.write(path, SR, (x * 32767).astype(np.int16))


def save_midi(path, notes, bpm=BPM):
    import pretty_midi

    STEP_S = 60 / bpm / 2
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    programs = {"lead": 0, "bass": 33, "pad": 89, **{v["name"]: v["program"] for v in LAYERS.values()}}
    inst = {k: pretty_midi.Instrument(program=p, name=k) for k, p in programs.items()}
    for n in notes:
        kind = n.get("kind", LAYERS[n["layer"]]["name"])
        vel = int(n.get("vel", LAYERS[n["layer"]]["vel"]))
        inst[kind].notes.append(pretty_midi.Note(vel, n["midi"], n["onset"] * STEP_S, (n["onset"] + n["dur"]) * STEP_S))
    pm.instruments.extend(i for i in inst.values() if i.notes)
    pm.write(str(path))


# ---------------------------------------------------------------- melody -> silhouette (= notebook 03)
CW, CH = 768, 384
BASE, MIN_H, MAX_H = 0.90, 0.12, 0.72
WIDTH_GAIN = 1.5
GREY = {0: 90, 1: 150, 2: 210}


def note_boxes(notes, total_steps, lo, hi):
    """Each note as a building box in silhouette pixels: (x0, x1, height_px, layer, idx)."""
    px = CW / total_steps
    boxes = []
    for n in notes:
        frac = (n["midi"] - lo) / max(hi - lo, 1)
        h = (MIN_H + (MAX_H - MIN_H) * frac) * CH
        w = max(6, n["dur"] * px * WIDTH_GAIN)
        cx = (n["onset"] + n["dur"] / 2) * px
        boxes.append((max(cx - w / 2, 0), min(cx + w / 2, CW), h, n.get("layer", 2), frac))
    return boxes


def silhouette(notes, total_steps, lo, hi):
    img = np.zeros((CH, CW), np.uint8)
    for x0, x1, h, layer, _ in sorted(note_boxes(notes, total_steps, lo, hi), key=lambda b: b[3]):
        img[int(BASE * CH - h):int(BASE * CH), int(x0):int(x1)] = GREY[layer]
    return img


def control_from_silhouette(sil):
    import cv2

    e = cv2.Canny(sil, 20, 60)
    return cv2.dilate(e, np.ones((2, 2), np.uint8))


# ---------------------------------------------------------------- round-trip metrics
ENV_BINS = 192


def envelope_from_spans(spans):
    """spans: list of (x0, x1, level) in [0,1] x-units, level in [0,1]. Returns the top-of-skyline
    melody envelope: per x-bin, the highest level sounding there (rests = 0)."""
    env = np.zeros(ENV_BINS)
    for x0, x1, lv in spans:
        a, b = int(np.floor(x0 * ENV_BINS)), int(np.ceil(x1 * ENV_BINS))
        env[a:max(b, a + 1)] = np.maximum(env[a:max(b, a + 1)], lv)
    return env


def spans_from_notes(notes, total_steps, lo, hi):
    return [(x0 / CW, x1 / CW, frac) for x0, x1, _, _, frac in note_boxes(notes, total_steps, lo, hi)]


def spans_from_buildings(kept, H, W):
    """Extracted buildings -> spans, height levels min-max normalised and snapped to the scale
    exactly as build_notes does (so both sides are in 'scale degree' units)."""
    top_h = np.array([H - b["top"] for b in kept], float)
    hn = (top_h - top_h.min()) / (np.ptp(top_h) + 1e-9)
    q = np.round(hn * (len(SCALE) - 1)) / (len(SCALE) - 1)
    return [(b["x0"] / W, b["x1"] / W, float(v)) for b, v in zip(kept, q)]


def envelope_corr(a, b):
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def note_f1(spans_in, spans_out, level_tol=1.5 / (len(SCALE) - 1)):
    """Greedy one-to-one matching: same place (centres within half the input width, at least 2% of
    the frame) and same pitch (within 1.5 scale steps)."""
    used, tp = set(), 0
    for x0, x1, lv in sorted(spans_in, key=lambda s: -s[2]):
        c, half = (x0 + x1) / 2, max((x1 - x0) / 2, 0.02)
        best, bj = None, None
        for j, (y0, y1, mv) in enumerate(spans_out):
            if j in used:
                continue
            dc = abs((y0 + y1) / 2 - c)
            if dc <= half and abs(mv - lv) <= level_tol and (best is None or dc < best):
                best, bj = dc, j
        if bj is not None:
            used.add(bj)
            tp += 1
    p = tp / max(len(spans_out), 1)
    r = tp / max(len(spans_in), 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), n_in=len(spans_in), n_out=len(spans_out))


def save_json(path, obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    Path(path).write_text(json.dumps(obj, indent=1, default=conv))
