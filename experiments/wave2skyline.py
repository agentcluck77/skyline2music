"""Waveform -> skyline silhouette, without turning the audio into notes first.

The note route (audio2skyline.py) pitch-tracks ONE melody line and draws one building per note, so chords, drums,
full mixes and speech come out wrong or empty. Here the silhouette is built from the signal itself:

  * building boundaries = onsets (peaks of spectral flux: where the spectrum suddenly gains energy), so a drum hit,
    a strummed chord or a syllable starts a building just like a note does; long sounds with no onset are split
    where the loudness dips by >= 3 dB
  * building height    = the segment's peak loudness, scaled over the clip's own range (quietest segment = 25% of
    the frame, loudest = 72%), like the melody silhouettes scale over the tune's own pitch range
  * setbacks           = how long the sound stays loud: the middle tier spans the frames within 12 dB of the peak,
    the top tier those within 6 dB, at the time they happen. A sustained sound is a plain block, a decaying hit a
    wide base with a narrow tower on its left, a swell a tower in the middle
  * grey level         = which band stands out most against the clip's average (low = near, mid, high = far):
    unused by the Canny edges, kept for a depth-ControlNet try later

Two encodings to compare:
  "loud"  one row as above
  "bands" three rows, one per frequency band, drawn far to near on the same segments: high band = thin back towers,
          mid = middle row, low (bass) = wide front row; each row's heights from that band's own loudness

    .venv/bin/python experiments/wave2skyline.py demo                        # synthesise 9 test clips, run them all
    .venv/bin/python experiments/wave2skyline.py clip.m4a [--start 0] [--dur 15]
    .venv/bin/python experiments/wave2skyline.py roundtrip     # stage 2 on every clip above: ControlNet, SAM3, scores

Stage 2 (roundtrip): each silhouette -> SD1.5 + ControlNet, Canny (edges, as before) and depth (grey levels as
depth), 2 seeds, the note route's fixed prompt; plus the note route's own silhouette of the same audio (baseline) and
one image per clip with a prompt from the audio (brightness -> time of day, loudness range -> sky). Then SAM3 +
the ground-line decoder from melody2skyline.py read the buildings back. Scores per image: outline r (silhouette
outline vs read-back outline), buildings found (recall / precision), which clip it is (top1), and the read-back
outline vs the audio's loudness curve. ~25 s per image on an M4 Pro; images and SAM3 masks are cached.

No image model is used yet: this stage is for looking at the silhouettes before spending GPU time.
Writes outputs/w2s/: clips/*.wav (demo), <name>_{loud,bands}.png, <name>_{loud,bands}_control.png (Canny),
<name>.json (segments + clip features), fig_<name>.png, fig_w2s_overview.png (demo).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import contextlib
import io
import json
import subprocess
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

import audio2skyline as A
import melody2skyline as X
from s2m import core as C

OUT = C.OUT / "w2s"
SR = A.SR  # 16 kHz, from A.load
N_FFT, HOP = 1024, 256  # 64 ms window, 16 ms hop (= the YIN frames)
HOP_S = HOP / SR
BANDS = {"low": (30, 250), "mid": (250, 2000), "high": (2000, 8000)}
LAYER_OF_BAND = {"low": 2, "mid": 1, "high": 0}  # near / mid / far, as C.GREY

FLOOR_DB = 40  # frames more than 40 dB below the clip's loudest are silence
ONSET_DELTA = 0.07  # an onset must stand this far (of the clip's max flux) above the local median flux ...
ONSET_ABS = 50  # ... and at least this far in absolute flux units (audio peak-normalised by A.load). Measured on the
#                 demo clips: real note / drum onsets 300-1700, a steady pad's beating <= 10. Without it, a clip with
#                 no onsets (relative threshold only) turns its own noise into buildings
MIN_SEG_PX = 14  # narrowest building, in silhouette pixels (thinner ones do not survive ControlNet)
MAX_SEGS = 40  # as audio2skyline's MAX_NOTES
SPLIT_PX = 120  # a segment wider than this is split at its deepest loudness dip ...
SPLIT_DIP_DB = 6  # ... if the loudness (smoothed over 0.4 s) dips at least this deep
GAP_PX = 6  # gap between neighbouring buildings (the gap2 lesson: separate buildings stay separate)
MIN_H, MAX_H = X.GAP2_MIN_H, C.MAX_H  # 0.25 / 0.72 of the frame, as gap2
MIN_RANGE_DB = 12  # see scale_params
TIERS = ((12, 0.50), (6, 0.75))  # (dB below the segment's peak, height of that tier's base as a fraction of H)
BAND_FLOOR_DB = 30  # a band quieter than its own clip max minus this, in a segment, puts no building in that row
BAND_ROWS = (  # far to near: band, height range (fractions of the frame), width (fraction of the segment)
    ("high", (0.40, 0.80), 0.35),
    ("mid", (0.28, 0.62), 0.65),
    ("low", (0.14, 0.46), 1.00),
)
ENCODINGS = ("loud", "bands")


# ---------------------------------------------------------------- features
def features(x):
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n = 1 + (len(x) - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(x, (n, N_FFT), (x.strides[0] * HOP, x.strides[0]))
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1))
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    power = spec ** 2
    logs = np.log1p(100 * spec)
    flux = np.maximum(np.diff(logs, axis=0, prepend=logs[:1]), 0).sum(1)
    return dict(
        db=20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9),
        band_db={b: 10 * np.log10(power[:, (freqs >= lo) & (freqs < hi)].sum(1) + 1e-12) for b, (lo, hi) in BANDS.items()},
        centroid=(power * freqs).sum(1) / (power.sum(1) + 1e-12),
        flux=flux,
        spec_db=20 * np.log10(spec + 1e-6), freqs=freqs)


# ---------------------------------------------------------------- segmentation
def segments(F):
    """Frame ranges [a, e) of the buildings, the clip's sounding span, and pixels per frame."""
    db = median_filter(F["db"], 5)
    sound = db >= db.max() - FLOOR_DB
    idx = np.nonzero(sound)[0]
    f0, f1 = idx[0], idx[-1] + 1
    ppf = C.CW / (f1 - f0)  # silhouette pixels per frame: the clip's sounding span fills the width
    min_gap = max(1, int(np.ceil(MIN_SEG_PX / ppf)))

    flux = F["flux"]
    thr = median_filter(flux, int(0.5 / HOP_S) | 1) + max(ONSET_ABS, ONSET_DELTA * flux.max())
    pk, _ = find_peaks(flux - thr, height=0, distance=min_gap)
    pk = pk[(pk > f0) & (pk < f1 - min_gap)]
    if len(pk) > MAX_SEGS - 1:  # keep the strongest onsets
        pk = np.sort(pk[np.argsort(flux[pk])[::-1][:MAX_SEGS - 1]])
    bounds = [f0]
    for p in pk:
        if p - bounds[-1] >= min_gap:
            bounds.append(int(p))
    bounds.append(f1)

    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        on = np.nonzero(sound[a:b])[0]
        if len(on):
            segs.append((a, a + on[-1] + 1))  # trailing silence becomes a gap (a rest)

    sm = uniform_filter1d(F["db"], int(0.4 / HOP_S))
    out, todo = [], list(segs)
    while todo:  # split long onset-free segments where the loudness dips
        a, e = todo.pop(0)
        if (e - a) * ppf > SPLIT_PX and len(out) + len(todo) + 1 < MAX_SEGS and e - a > 2 * min_gap:
            v = sm[a:e]  # depth of a dip at j = the lower of the loudest points left / right of it, minus v[j]
            dips = np.minimum(np.maximum.accumulate(v), np.maximum.accumulate(v[::-1])[::-1]) - v
            dips[:min_gap] = dips[-min_gap:] = -1
            j = a + int(np.argmax(dips))
            if dips[j - a] >= SPLIT_DIP_DB:
                todo[:0] = [(a, j), (j, e)]
                continue
        out.append((a, e))
    return out, f0, f1, ppf


def describe(F, segs):
    """Per segment: peak loudness, the frames within 12 / 6 dB of it, band peaks and the band that stands out."""
    db = uniform_filter1d(F["db"], 3)
    allf = np.concatenate([np.arange(a, e) for a, e in segs])
    band_mean = {b: v[allf].mean() for b, v in F["band_db"].items()}
    band_max = {b: v[allf].max() for b, v in F["band_db"].items()}
    out = []
    for a, e in segs:
        p = db[a:e].max()
        tiers = []
        for below, _ in TIERS:
            on = np.nonzero(db[a:e] >= p - below)[0]
            tiers.append((a + on[0], a + on[-1] + 1))
        bp = {b: float(v[a:e].max()) for b, v in F["band_db"].items()}
        dom = max(BANDS, key=lambda b: F["band_db"][b][a:e].mean() - band_mean[b])
        out.append(dict(a=a, e=e, peak_db=float(p), tiers=tiers, band_peak=bp,
                        band_on={b: bool(bp[b] >= band_max[b] - BAND_FLOOR_DB) for b in BANDS},
                        dominant=dom, centroid=float(F["centroid"][a:e].mean())))
    return out


def scale_params(v):
    """dB -> 0..1 height level: the clip's own range, but never stretched over less than MIN_RANGE_DB, so a tune played
    at an even volume (Ode to Joy varies 1.6 dB) stays an even skyline instead of amplified noise. Returns (mid, span):
    level = 0.5 + (dB - mid) / span. These two numbers travel with the image, for decoding heights back to dB."""
    v = np.asarray(v, float)
    return float((v.min() + v.max()) / 2), float(max(np.ptp(v), MIN_RANGE_DB))


def scale(v):
    mid, span = scale_params(v)
    return np.clip(0.5 + (np.asarray(v, float) - mid) / span, 0, 1)


# ---------------------------------------------------------------- silhouettes
def rects(D, f0, ppf, enc):
    """Buildings as rectangles standing on the ground line: (x0, x1, height_px, grey), drawn in list order."""
    X0 = lambda f: (f - f0) * ppf
    out = []
    if enc == "loud":
        for d, lv in zip(D, scale([d["peak_db"] for d in D])):
            x0, x1 = X0(d["a"]) + GAP_PX / 2, X0(d["e"]) - GAP_PX / 2
            H = (MIN_H + (MAX_H - MIN_H) * lv) * C.CH
            g = C.GREY[LAYER_OF_BAND[d["dominant"]]]
            parts, px0, px1 = [(x0, x1, TIERS[0][1] * H)], x0, x1
            for (ta, te), top in zip(d["tiers"], [t[1] for t in TIERS[1:]] + [1.0]):
                w = max(6, 0.2 * (x1 - x0), X0(te) - X0(ta))
                if w >= 0.85 * (px1 - px0):  # nearly as wide as the tier below: no ledge
                    tx0, tx1 = px0, px1
                else:
                    tx0 = float(np.clip(X0(ta), px0, px1 - w))
                    tx1 = tx0 + w
                parts.append((tx0, tx1, top * H))
                px0, px1 = tx0, tx1
            out += [(a, b, h, g) for a, b, h in parts]
    else:
        for band, (lo, hi), wf in BAND_ROWS:
            on = [d for d in D if d["band_on"][band]]
            for d, lv in zip(on, scale([d["band_peak"][band] for d in on])):
                x0, x1 = X0(d["a"]) + GAP_PX / 2, X0(d["e"]) - GAP_PX / 2
                w = max(6, wf * (x1 - x0))
                c = (x0 + x1) / 2
                out.append((c - w / 2, c + w / 2, (lo + (hi - lo) * lv) * C.CH, C.GREY[LAYER_OF_BAND[band]]))
    return out


def draw(R):
    img = np.zeros((C.CH, C.CW), np.uint8)
    g = int(C.BASE * C.CH)
    for x0, x1, h, grey in R:
        img[max(0, int(g - h)):g, max(0, int(x0)):min(C.CW, int(np.ceil(x1)))] = grey
    return img


def note_route(x):
    """The existing route on the same audio: YIN -> notes -> gap2 silhouette. None if it finds no notes."""
    try:
        f0, ap, rms = A.yin(x)
    except IndexError:  # A.yin's parabolic step can push the lag out of range on unpitched audio (drums)
        return None, 0
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            notes, steps, _ = A.notes_from_pitch(f0, ap, rms)
    except SystemExit:
        return None, 0
    return X.silhouette(notes, steps, "gap2"), len(notes)


# ---------------------------------------------------------------- one clip
def run(name, x):
    F = features(x)
    segs, f0, f1, ppf = segments(F)
    D = describe(F, segs)
    sil = {enc: draw(rects(D, f0, ppf, enc)) for enc in ENCODINGS}
    for enc, s in sil.items():
        Image.fromarray(s).save(OUT / f"{name}_{enc}.png")
        Image.fromarray(C.control_from_silhouette(s)).save(OUT / f"{name}_{enc}_control.png")
    nr, n_notes = note_route(x)
    if nr is not None:
        Image.fromarray(nr).save(OUT / f"{name}_notes.png")
    else:
        (OUT / f"{name}_notes.png").unlink(missing_ok=True)
    db = np.maximum(uniform_filter1d(F["db"], 5)[f0:f1], F["db"].max() - FLOOR_DB)
    onsets_s = np.array([d["a"] for d in D]) * HOP_S
    info = dict(
        name=name, seconds=float((f1 - f0) * HOP_S), start_s=float(f0 * HOP_S), n_segments=len(D), note_route_notes=n_notes,
        loud_range_db=[min(d["peak_db"] for d in D), max(d["peak_db"] for d in D)],
        loud_scale=scale_params([d["peak_db"] for d in D]),  # (mid, span): travels with the image, for decoding
        loud_curve=np.interp(np.linspace(0, len(db) - 1, C.ENV_BINS), np.arange(len(db)), db),  # for read-back scores
        onset_interval_s=float(np.median(np.diff(onsets_s))) if len(D) > 2 else None,
        centroid_hz=float(np.mean([d["centroid"] for d in D])),
        segments=[dict(t0=d["a"] * HOP_S, t1=d["e"] * HOP_S, x0=(d["a"] - f0) * ppf, x1=(d["e"] - f0) * ppf,
                       **{k: d[k] for k in ("peak_db", "band_peak", "band_on", "dominant", "centroid")}) for d in D])
    C.save_json(OUT / f"{name}.json", info)
    figure(name, x, F, D, f0, f1, sil, nr, n_notes)
    print(f"  {name:16s} {info['seconds']:5.1f} s  {len(D):2d} buildings   note route: {n_notes} notes")
    return sil, nr, n_notes


def figure(name, x, F, D, f0, f1, sil, nr, n_notes):
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1.15, 1.15])
    t = np.arange(len(F["db"])) * HOP_S
    ax = fig.add_subplot(gs[0, :])
    ax.plot(np.arange(len(x)) / SR, x, color="#c9d1d9", lw=0.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks([])
    a2 = ax.twinx()
    a2.plot(t, F["db"], color="#1d3557", lw=1, label="loudness (dB)")
    a2.plot(t, F["db"].max() - 40 + 40 * F["flux"] / (F["flux"].max() + 1e-9), color="#e76f51", lw=0.7, alpha=0.7, label="onset strength")
    for d in D:
        a2.axvline(d["a"] * HOP_S, color="#e76f51", lw=0.8, ls="--")
        a2.plot([d["a"] * HOP_S, d["e"] * HOP_S], [d["peak_db"]] * 2, color="#2a9d8f", lw=3)
        for (ta, te), (below, _) in zip(d["tiers"], TIERS):
            a2.plot([ta * HOP_S, te * HOP_S], [d["peak_db"] - below] * 2, color="#2a9d8f", lw=1, alpha=0.6)
    a2.set_ylim(F["db"].max() - 45, F["db"].max() + 3)
    a2.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0, len(x) / SR)
    ax.set_title(f"{name}: waveform, loudness, onsets (dashed = building boundaries; green = segment peak, "
                 f"thin = the 12 / 6 dB tiers)", fontsize=10)
    ax = fig.add_subplot(gs[1, :])
    ax.imshow(F["spec_db"].T, origin="lower", aspect="auto", cmap="magma",
              extent=(0, t[-1], 0, F["freqs"][-1]), vmin=F["spec_db"].max() - 80)
    ax.set_yscale("symlog", linthresh=500)
    ax.set_ylim(30, SR / 2)
    for lo, _ in list(BANDS.values())[1:]:
        ax.axhline(lo, color="w", lw=0.8, ls=":")
    ax.set_xlim(0, len(x) / SR)
    ax.set_ylabel("Hz")
    ax.set_title("spectrogram; dotted = the low / mid / high band edges (250, 2000 Hz)", fontsize=10)
    panels = [(sil["loud"], "waveform route: loud"), (sil["bands"], "waveform route: bands"),
              (nr, f"note route (YIN, gap2): {n_notes} notes")]
    for c, (im, title) in enumerate(panels):
        b = fig.add_subplot(gs[2, c])
        if im is None:
            b.text(0.5, 0.5, "no pitched notes found", ha="center", va="center", transform=b.transAxes)
            b.set_facecolor("black")
        else:
            b.imshow(im, cmap="gray", vmin=0, vmax=255)
        b.set_title(title, fontsize=10)
        b.set_xticks([])
        b.set_yticks([])
        if im is not None:
            b = fig.add_subplot(gs[3, c])
            b.imshow(C.control_from_silhouette(im), cmap="gray")
            b.set_title("ControlNet input (Canny)", fontsize=10)
            b.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_{name}.png", dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- demo clips (synthesised, so no licences needed)
DSR = C.SR


def tune(seq, step_s=0.25, kind="lead", vel=lambda i: 90):
    notes, t = [], 0
    for i, (m, d) in enumerate(seq):
        if m is not None:
            notes.append(dict(midi=m, onset=t, dur=d, layer=2, kind=kind, vel=vel(i), xc=C.CW / 2))
        t += d
    return C.render_notes(notes, C.CW, step_s=step_s).mean(1)


def chords(step_s=0.25):
    prog = [(48, (60, 64, 67)), (53, (60, 65, 69)), (55, (59, 62, 67)), (48, (60, 64, 67)),
            (45, (57, 60, 64)), (53, (57, 60, 65)), (55, (59, 62, 65)), (48, (55, 60, 64))]
    vels = [70, 85, 100, 75, 60, 90, 115, 80]
    notes = []
    for i, ((bass, tri), v) in enumerate(zip(prog, vels)):
        notes += [dict(midi=bass, onset=4 * i, dur=4, layer=2, kind="bass", vel=v, xc=C.CW / 2)]
        notes += [dict(midi=m, onset=4 * i, dur=4, layer=2, kind="near", vel=v, xc=C.CW / 2) for m in tri]
    return C.render_notes(notes, C.CW, step_s=step_s).mean(1)


def drum(kind, rng):
    t = np.arange(int(0.5 * DSR)) / DSR
    if kind == "kick":
        return np.sin(2 * np.pi * np.cumsum(45 + 75 * np.exp(-t * 30)) / DSR) * np.exp(-t * 9)
    noise = rng.standard_normal(len(t))
    if kind == "snare":
        return 0.7 * noise * np.exp(-t * 18) + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)
    return 0.35 * np.diff(noise, prepend=0) * np.exp(-t * 60)  # hat: high-passed noise


def drums(bars=4, sixteenth=0.125):
    rng = np.random.default_rng(0)
    out = np.zeros(int((bars * 16 * sixteenth + 0.6) * DSR))

    def hit(k, step, v):
        s = int(step * sixteenth * DSR)
        w = drum(k, rng) * v
        out[s:s + len(w)] += w

    for b in range(bars):
        o = 16 * b
        if b < bars - 1:
            for s in range(0, 16, 2):
                hit("hat", o + s, 0.9 if s % 4 == 0 else 0.5)
            for s in (0, 8, 10):
                hit("kick", o + s, 1.0)
            for s in (4, 12):
                hit("snare", o + s, 0.8)
        else:  # fill: snare 16ths getting louder
            hit("kick", o, 1.0)
            for s in range(16):
                hit("snare", o + s, 0.15 + 0.85 * s / 15)
    return out


def swell(seconds=12):
    t = np.arange(int(seconds * DSR)) / DSR
    amp = 0.05 + sum(p * np.exp(-0.5 * ((t - c) / 0.9) ** 2) for c, p in ((2, 0.45), (6, 1.0), (10, 0.7)))
    pad = sum(np.sin(2 * np.pi * f * t) + np.sin(2 * np.pi * f * 1.003 * t) for f in (130.8, 261.6, 329.6, 392.0))
    return pad * amp * np.minimum(t / 0.3, 1)


def mixdown(*parts):
    n = max(len(p) for _, p in parts)
    out = np.zeros(n)
    for g, p in parts:
        out[:len(p)] += g * p / (np.abs(p).max() + 1e-9)
    return out


def demo_clips():
    d = OUT / "clips"
    d.mkdir(parents=True, exist_ok=True)
    ode = tune(X.TUNES["ode_to_joy"])
    clips = {
        "ode_to_joy": ode,  # one melody line: the note route's home ground
        "amazing_grace": tune(X.TUNES["amazing_grace"], step_s=0.3),
        "crescendo": tune([(64, 2)] * 12, vel=lambda i: 20 + 9 * i),  # same note, louder and louder
        "chords": chords(),
        "drums": drums(),
        "full_mix": mixdown((0.6, ode), (0.35, chords()), (0.5, drums())),
        "swell": swell(),  # sustained pad, three swells, no onsets
    }
    paths = {}
    for k, w in clips.items():
        p = d / f"{k}.wav"
        wavfile.write(p, DSR, (w / (np.abs(w).max() + 1e-9) * 0.9 * 32767).astype(np.int16))
        paths[k] = p
    p = d / "speech.aiff"
    if not p.exists():  # macOS text-to-speech; it can write the file and then hang, so give it a timeout
        try:
            subprocess.run(["say", "-o", str(p), "Every building in a city skyline could be a note, "
                            "and every note could be a building. Listen to the city."], capture_output=True, timeout=30)
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
    if p.exists() and p.stat().st_size > 10000:
        paths["speech"] = p
    return paths


def overview(rows):
    fig, ax = plt.subplots(len(rows), 3, figsize=(15, 1.9 * len(rows)), squeeze=False)
    for r, (name, sil, nr, n_notes) in enumerate(rows):
        for c, (im, t) in enumerate([(sil["loud"], "loud"), (sil["bands"], "bands"), (nr, f"note route ({n_notes} notes)")]):
            if im is None:
                ax[r, c].imshow(np.zeros((C.CH, C.CW)), cmap="gray")
                ax[r, c].text(C.CW / 2, C.CH / 2, "no pitched notes found", color="w", ha="center", va="center")
            else:
                ax[r, c].imshow(im, cmap="gray", vmin=0, vmax=255)
            ax[r, c].set_title(f"{name}: {t}", fontsize=9)
            ax[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_w2s_overview.png", dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- stage 2: ControlNet, then read back with SAM3
GEN = OUT / "gen"
CONTROLNETS = {"canny": "lllyasviel/sd-controlnet-canny", "depth": "lllyasviel/sd-controlnet-depth"}
SEEDS = (0, 1)
# Prompt from global features ("mood" images only; every other image uses the note route's fixed prompt X.PROMPT so
# the two routes are compared on equal terms). Thresholds set by looking at the 8 demo clips: brightness (spectral
# centroid) -> time of day, loudness range -> sky.
MOOD = dict(time=((350, "at night, city lights glowing"), (1000, "at dusk"), (1e9, "at midday, bright sunlight")),
            sky=((6, "clear calm sky"), (15, "scattered clouds"), (1e9, "dramatic stormy clouds")))
MOOD_PROMPT = ("photo of a city skyline {time}, tall glass skyscrapers, {sky}, calm water in the foreground, "
               "sharp focus, high quality")


def mood_prompt(info):
    pick = lambda table, v: next(t for lim, t in table if v < lim)
    r = info["loud_range_db"]
    return MOOD_PROMPT.format(time=pick(MOOD["time"], info["centroid_hz"]), sky=pick(MOOD["sky"], r[1] - r[0]))


def silhouette_of(clip, enc):
    return np.asarray(Image.open(OUT / f"{clip}_{enc}.png"))


def control_image(sil, ctrl):
    """canny: the edges, as every earlier experiment. depth: the grey levels as depth (bright = near), black sky = far,
    water below the ground line getting nearer towards the bottom of the frame."""
    import cv2

    if ctrl == "canny":
        d = C.control_from_silhouette(sil)
    else:
        d = sil.astype(np.float32)
        g = int(C.BASE * C.CH)
        d[g:] = np.linspace(110, 255, C.CH - g)[:, None]
        d = cv2.GaussianBlur(d, (0, 0), 1.5).astype(np.uint8)
    return Image.fromarray(np.stack([d] * 3, -1))


def roundtrip_cases(clips):
    out = {}
    for n in clips:
        info = json.load(open(OUT / f"{n}.json"))
        for enc in ENCODINGS:
            for ctrl in CONTROLNETS:
                for sd in SEEDS:
                    out[f"{n}__{enc}__{ctrl}__s{sd}"] = dict(clip=n, enc=enc, ctrl=ctrl, seed=sd, prompt=X.PROMPT)
        if (OUT / f"{n}_notes.png").exists():  # the note route's silhouette, through the same pipeline (baseline)
            for sd in SEEDS:
                out[f"{n}__notes__canny__s{sd}"] = dict(clip=n, enc="notes", ctrl="canny", seed=sd, prompt=X.PROMPT)
        out[f"{n}__loud__canny__mood"] = dict(clip=n, enc="loud", ctrl="canny", seed=0, prompt=mood_prompt(info))
    return out


def generate(todo):
    todo = {k: c for k, c in todo.items() if not (GEN / f"{k}.png").exists()}
    if not todo:
        return
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    def make(dtype):
        cns = {k: ControlNetModel.from_pretrained(v, torch_dtype=dtype) for k, v in CONTROLNETS.items()}
        base = StableDiffusionControlNetPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cns["canny"], torch_dtype=dtype, variant="fp16",
            safety_checker=None, requires_safety_checker=False)
        base.scheduler = UniPCMultistepScheduler.from_config(base.scheduler.config)
        pipes = {}
        for k, cn in cns.items():
            p = StableDiffusionControlNetPipeline(**{**base.components, "controlnet": cn},
                                                  requires_safety_checker=False).to(C.DEVICE)
            p.set_progress_bar_config(disable=True)
            pipes[k] = p
        return pipes

    dtype = torch.float16 if C.DEVICE in ("cuda", "mps") else torch.float32
    pipes = make(dtype)
    for i, (k, c) in enumerate(todo.items(), 1):
        cimg = control_image(silhouette_of(c["clip"], c["enc"]), c["ctrl"])
        t0 = time.time()
        while True:
            g = torch.Generator("cpu").manual_seed(c["seed"])
            im = pipes[c["ctrl"]](c["prompt"], image=cimg, negative_prompt=X.NEG2, num_inference_steps=25,
                                  guidance_scale=7.5, controlnet_conditioning_scale=1.0, width=C.CW, height=C.CH,
                                  generator=g).images[0]
            if np.asarray(im).mean() > 3 or dtype == torch.float32:
                break
            print("  fp16 gave a black image; switching to fp32")
            del pipes
            C.free()
            dtype = torch.float32
            pipes = make(dtype)
        im.save(GEN / f"{k}.png")
        print(f"  gen {i}/{len(todo)} {k} ({time.time() - t0:.1f}s)", flush=True)
    del pipes
    C.free()


def segment(todo):
    """SAM3 on every generated image (cached). False if SAM3 cannot be loaded (gated model, not logged in)."""
    X.OUT = GEN  # X.segment reads <key>.png and writes <key>.npz in X.OUT
    try:
        X.segment(list(todo))
    except Exception as e:  # noqa: BLE001  (gated repo / no token surfaces as several exception types)
        print(f"  SAM3 not available ({type(e).__name__}: {str(e).splitlines()[0][:120]})\n"
              "  -> request access at https://huggingface.co/facebook/sam3, run `.venv/bin/hf auth login`, re-run.\n"
              "     Images are cached; only the read-back is missing.")
        return False
    return True


def roof(mask):
    """Skyline outline: per ENV_BINS column bin, the highest masked pixel above the ground line (fraction of frame)."""
    has = mask.any(0)
    h = np.where(has, (C.BASE * C.CH - mask.argmax(0)) / C.CH, 0).clip(0)
    return h.reshape(C.ENV_BINS, -1).max(1)


def filled(r):
    """Close the gaps between buildings, for comparing an outline with a continuous loudness curve."""
    from scipy.ndimage import maximum_filter1d

    return np.where(r > 0, r, maximum_filter1d(r, 5))


def runs(row):
    d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def readback(k, c):
    z = np.load(GEN / f"{k}.npz")
    kept = C.select_buildings(z["masks"], z["scores"], None, top_cut=0.85, dedupe="contain")[0] if len(z["masks"]) else []
    kept = [b for b in kept if b["bottom"] >= (C.BASE - X.GROUND_TOL) * C.CH]  # the ground-line decoder
    union = np.any([z["masks"][b["i"]] for b in kept], 0) if kept else np.zeros((C.CH, C.CW), bool)
    sil = silhouette_of(c["clip"], c["enc"])
    r_in, r_out = roof(sil > 0), roof(union)
    ins = runs(sil[int(C.BASE * C.CH) - 2] > 0)  # input buildings = runs along the bottom row
    used, hit = set(), 0
    for x0, x1 in ins:  # greedy, as X.score: nearest unused building whose centre lies within the input's own span
        cand = [(abs((b["x0"] + b["x1"]) / 2 - (x0 + x1) / 2), j) for j, b in enumerate(kept)
                if j not in used and abs((b["x0"] + b["x1"]) / 2 - (x0 + x1) / 2) <= max((x1 - x0) / 2, 0.02 * C.CW)]
        if cand:
            used.add(min(cand)[1])
            hit += 1
    loud = np.array(json.load(open(OUT / f"{c['clip']}.json"))["loud_curve"])
    return dict(roof_in=r_in, roof_out=r_out, n_in=len(ins), n_out=len(kept), recall=hit / max(len(ins), 1),
                precision=hit / max(len(kept), 1), roof_r=C.envelope_corr(r_in, r_out),
                audio_r_sil=C.envelope_corr(filled(r_in), loud), audio_r_img=C.envelope_corr(filled(r_out), loud),
                kept=[(int(b["x0"]), int(b["x1"])) for b in kept])


def score_all(CS):
    res = {k: dict(c, **readback(k, c)) for k, c in CS.items()}
    for k, r in res.items():  # identification: which clip's silhouette outline (same encoding) is this image closest to?
        cands = {c["clip"]: c["roof_in"] for c in res.values() if c["enc"] == r["enc"]}
        r["top1"] = max(cands, key=lambda n: C.envelope_corr(cands[n], r["roof_out"])) == r["clip"]
        r["n_candidates"] = len(cands)
    return res


def summarise(res):
    keys = ("roof_r", "recall", "precision", "top1", "audio_r_sil", "audio_r_img")
    groups = {}
    for r in res.values():
        g = (r["enc"], r["ctrl"], "mood" if r["prompt"] != X.PROMPT else "fixed")
        groups.setdefault(g, []).append(r)
    print(f"\n  {'encoding / control / prompt':30s} " + " ".join(f"{k:>11s}" for k in keys) + "   n")
    table = {}
    for g, rs in sorted(groups.items()):
        m = {k: float(np.mean([r[k] for r in rs])) for k in keys}
        table["/".join(g)] = dict(m, n=len(rs))
        print(f"  {'/'.join(g):30s} " + " ".join(f"{m[k]:11.2f}" for k in keys) + f"  {len(rs):2d}")
    print("\n  per clip, fixed prompt, mean over seeds: outline r (loud canny | bands canny | note route canny)")
    for clip in sorted({r["clip"] for r in res.values()}):
        row = []
        for enc in ("loud", "bands", "notes"):
            v = [r["roof_r"] for r in res.values() if r["clip"] == clip and r["enc"] == enc and r["ctrl"] == "canny"
                 and r["prompt"] == X.PROMPT]
            row.append(f"{np.mean(v):5.2f}" if v else "   - ")
        print(f"    {clip:14s} " + " | ".join(row))
    return table


def rt_figures(CS, res):
    clips = sorted({c["clip"] for c in CS.values()})
    rows = [("loud", "canny", "s"), ("loud", "depth", "s"), ("bands", "canny", "s"), ("bands", "depth", "s"),
            ("notes", "canny", "s"), ("loud", "canny", "mood")]
    for clip in clips:
        have = [rw for rw in rows if any(c["clip"] == clip and c["enc"] == rw[0] and c["ctrl"] == rw[1] for c in CS.values())]
        fig, ax = plt.subplots(len(have), 3, figsize=(18, 2.6 * len(have)), squeeze=False)
        for r, (enc, ctrl, kind) in enumerate(have):
            keys = [f"{clip}__{enc}__{ctrl}__mood"] if kind == "mood" else [f"{clip}__{enc}__{ctrl}__s{s}" for s in SEEDS]
            ax[r, 0].imshow(control_image(silhouette_of(clip, enc), ctrl))
            ax[r, 0].set_title(f"{enc} / {ctrl}" + (" / prompt from the audio" if kind == "mood" else ""), fontsize=9)
            for j, k in enumerate(keys, 1):
                if not (GEN / f"{k}.png").exists():
                    continue
                ax[r, j].imshow(Image.open(GEN / f"{k}.png"))
                t = k.split("__")[-1]
                if k in (res or {}):
                    q = res[k]
                    xs = (np.arange(C.ENV_BINS) + 0.5) * C.CW / C.ENV_BINS
                    ax[r, j].plot(xs, C.BASE * C.CH - q["roof_in"] * C.CH, color="cyan", lw=1)
                    ax[r, j].plot(xs, C.BASE * C.CH - q["roof_out"] * C.CH, color="red", lw=1)
                    t += (f": outline r {q['roof_r']:.2f}, {q['n_out']} buildings for {q['n_in']}, "
                          f"vs loudness r {q['audio_r_img']:.2f}")
                if kind == "mood":
                    t = CS[k]["prompt"].split(", tall")[0].replace("photo of a city skyline ", "") + " / " + \
                        CS[k]["prompt"].split("skyscrapers, ")[1].split(", calm")[0]
                ax[r, j].set_title(t, fontsize=9)
        for a in ax.ravel():
            a.axis("off")
        fig.suptitle(f"{clip}: control image | seed 0 | seed 1   (cyan = silhouette outline, red = read back by SAM3)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(GEN / f"fig_rt_{clip}.png", dpi=75)
        plt.close(fig)
    cols = [("loud", "canny", "s0"), ("bands", "canny", "s0"), ("loud", "depth", "s0"), ("notes", "canny", "s0"),
            ("loud", "canny", "mood")]
    fig, ax = plt.subplots(len(clips), len(cols), figsize=(4.2 * len(cols), 2.3 * len(clips)), squeeze=False)
    for r, clip in enumerate(clips):
        for j, (enc, ctrl, s) in enumerate(cols):
            p = GEN / f"{clip}__{enc}__{ctrl}__{s}.png"
            if p.exists():
                ax[r, j].imshow(Image.open(p))
            ax[r, j].set_title(f"{clip}: " + ("note route" if enc == "notes" else f"{enc} / {ctrl}") +
                               (" / mood prompt" if s == "mood" else ""), fontsize=8)
            ax[r, j].axis("off")
    fig.tight_layout()
    fig.savefig(GEN / "fig_rt_overview.png", dpi=70)
    plt.close(fig)


def roundtrip():
    GEN.mkdir(parents=True, exist_ok=True)
    clips = sorted(p.stem for p in OUT.glob("*.json"))
    if not clips:
        sys.exit("no silhouettes yet: run `wave2skyline.py demo` (or on your own file) first")
    CS = roundtrip_cases(clips)
    print(f"{len(clips)} clips, {len(CS)} images")
    generate(CS)
    res = None
    if segment(CS):
        res = score_all(CS)
        table = summarise(res)
        C.save_json(GEN / "results.json", dict(summary=table, images={k: {kk: v for kk, v in r.items()
                                                                          if kk not in ("roof_in", "roof_out")}
                                                                      for k, r in res.items()}))
    rt_figures(CS, res)
    print("wrote", GEN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", help='an audio file, "demo" for the synthesised test clips, or "roundtrip" for stage 2 '
                                  '(ControlNet + SAM3 read-back on every clip silhouetted so far)')
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=15.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.audio == "roundtrip":
        roundtrip()
    elif a.audio == "demo":
        rows = []
        for k, p in demo_clips().items():
            try:
                x = A.load(p, 0, 30)
            except SystemExit as e:
                print(f"  {k}: skipped ({e})")
                continue
            rows.append((k, *run(k, x)))
        overview(rows)
    else:
        path = Path(a.audio).expanduser()
        name = "".join(ch if ch.isalnum() else "_" for ch in path.stem)[:40]
        run(name, A.load(path, a.start, a.dur))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
