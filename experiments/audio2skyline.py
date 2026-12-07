"""Audio file -> melody -> skyline image -> melody read back. Try the reverse direction on your own recording.

    .venv/bin/python experiments/audio2skyline.py path/to/clip.mp4 [--start 0] [--dur 15] [--seeds 2]

Any format macOS's afconvert can read (mp4/m4a/mp3/wav/aiff...). Works on ONE melody line: humming, whistling, a
single instrument, a clean solo voice. Full songs (chords, drums, backing) give wrong notes: that needs a learned
melody extractor, which this does not have.

Steps
  1. decode to 16 kHz mono (afconvert, built into macOS)
  2. pitch track with YIN (de Cheveigne & Kawahara 2002), written here in numpy: one pitch every 16 ms + voiced/unvoiced
  3. notes: round to semitones, median-smooth, cut where the pitch changes or the loudness dips, drop blips < 80 ms,
     snap to a 0.1 s grid; at most 40 notes (more makes buildings too thin to survive ControlNet)
  4. the frozen melody2skyline.py design: gap2 silhouette -> Canny -> SD1.5 + ControlNet -> SAM3 -> ground-line decoder
Writes outputs/m2s/audio/<name>/: <name>_extracted.wav (the notes found in your audio: check this first),
<name>_decoded.wav (the notes read back from the skyline), the generated images and fig_<name>.png.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import subprocess
import tempfile
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.ndimage import median_filter

import melody2skyline as X
from s2m import core as C

SR, FRAME, HOP = 16000, 1024, 256  # 64 ms window, 16 ms hop
FMIN, FMAX = 70.0, 1100.0
STEP_S = 0.1  # time grid for the melody (one silhouette "step")
MAX_NOTES = 40


def load(path, start, dur):
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "a.wav"
        r = subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(path), str(wav)],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"afconvert could not read {path}: {r.stderr.strip()}")
        with warnings.catch_warnings():  # afconvert writes an extra chunk scipy warns about
            warnings.simplefilter("ignore")
            sr, x = wavfile.read(wav)
    x = x.astype(np.float32) / 32768
    x = x[int(start * sr):int((start + dur) * sr)]
    if len(x) < sr:
        sys.exit("less than a second of audio in the chosen window")
    return x / (np.abs(x).max() + 1e-9)


def yin(x):
    """f0 (Hz, 0 = unvoiced), aperiodicity and RMS per hop."""
    n = 1 + (len(x) - FRAME) // HOP
    tmin, tmax = int(SR / FMAX), int(SR / FMIN)
    frames = np.lib.stride_tricks.as_strided(x, (n, FRAME), (x.strides[0] * HOP, x.strides[0]))
    W = FRAME // 2
    # difference function d(t) = sum (x_j - x_{j+t})^2 over a window of W, via FFT autocorrelation
    f = np.fft.rfft(frames, 2 * FRAME)
    acf = np.fft.irfft(f * np.conj(np.fft.rfft(frames[:, :W], 2 * FRAME)), 2 * FRAME)[:, :W]
    cs = np.cumsum(np.concatenate([np.zeros((n, 1)), frames ** 2], 1), 1)
    e0 = cs[:, W] - cs[:, 0]
    et = cs[:, np.arange(W) + W] - cs[:, np.arange(W)]
    d = e0[:, None] + et - 2 * acf
    d[:, 0] = 0
    cmnd = d * np.arange(W) / (np.cumsum(d, 1) + 1e-12)  # cumulative mean normalised difference
    cmnd[:, 0] = 1
    f0, ap = np.zeros(n), np.ones(n)
    for i in range(n):
        c = cmnd[i, tmin:tmax]
        below = np.nonzero(c < 0.15)[0]
        t = below[0] if len(below) else int(np.argmin(c))
        while t + 1 < len(c) and c[t + 1] < c[t]:  # walk to the bottom of that dip
            t += 1
        t0 = t + tmin
        if 1 <= t0 < W - 1:  # parabolic interpolation
            a, b, cc = cmnd[i, t0 - 1], cmnd[i, t0], cmnd[i, t0 + 1]
            t0 = t0 + 0.5 * (a - cc) / (a - 2 * b + cc + 1e-12)
        f0[i], ap[i] = SR / t0, cmnd[i, int(round(t0))] if int(round(t0)) < W else 1
    rms = np.sqrt((frames ** 2).mean(1))
    return f0, ap, rms


def notes_from_pitch(f0, ap, rms):
    voiced = (ap < 0.25) & (rms > 0.06 * rms.max())
    midi = np.where(voiced, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    m = np.round(median_filter(np.nan_to_num(midi, nan=-100), 7))  # smooth jitter / single-frame octave jumps
    m[m < 20] = np.nan
    hop_s = HOP / SR
    notes, i, n = [], 0, len(m)
    while i < n:
        if np.isnan(m[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and m[j + 1] == m[i]:
            j += 1
        seg = np.arange(i, j + 1)  # split one pitch run where the loudness dips (re-struck same note)
        cuts = [k for k in seg[2:-2] if rms[k] < 0.55 * np.median(rms[seg]) and rms[k] <= rms[k - 1] and rms[k] <= rms[k + 1]]
        for a, b in zip([i] + cuts, cuts + [j + 1]):
            if (b - a) * hop_s >= 0.08:
                notes.append(dict(midi=int(m[i]), t0=a * hop_s, t1=b * hop_s))
        i = j + 1
    if not notes:
        sys.exit("no pitched notes found: is it a single melody line, loud enough?")
    med = np.median([n["midi"] for n in notes])
    kept = [n for n in notes if abs(n["midi"] - med) <= 15]  # octave errors / stray noises far from the tune
    if len(kept) > MAX_NOTES:
        print(f"  {len(kept)} notes found; keeping the first {MAX_NOTES} (use --start/--dur for another part)")
        kept = kept[:MAX_NOTES]
    t_start = kept[0]["t0"]
    out = []
    for n in kept:
        on = int(round((n["t0"] - t_start) / STEP_S))
        du = max(1, int(round((n["t1"] - n["t0"]) / STEP_S)))
        if out and on < out[-1]["onset"] + out[-1]["dur"]:  # grid collisions: start after the previous note
            on = out[-1]["onset"] + out[-1]["dur"]
        out.append(dict(midi=n["midi"], onset=on, dur=du, layer=1 + len(out) % 2))
    return out, max(n["onset"] + n["dur"] for n in out), midi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=15.0)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    path = Path(a.audio).expanduser()
    name = "".join(ch if ch.isalnum() else "_" for ch in path.stem)[:40]
    out = C.OUT / "m2s" / "audio" / name
    out.mkdir(parents=True, exist_ok=True)
    X.OUT = out  # the melody2skyline helpers read and write here

    x = load(path, a.start, a.dur)
    f0, aper, rms = yin(x)
    notes, steps, midi_track = notes_from_pitch(f0, aper, rms)
    lo, hi = min(n["midi"] for n in notes), max(n["midi"] for n in notes)
    print(f"{name}: {len(notes)} notes, MIDI {lo}-{hi}, {steps * STEP_S:.1f} s")
    synth = lambda ns: C.render_notes([dict(n, kind="lead", vel=90, xc=C.CW / 2) for n in ns], C.CW, step_s=STEP_S)
    C.save_wav(out / f"{name}_extracted.wav", synth(notes))

    M = {name: (notes, steps)}
    CS = {f"{name}__gap2__s{sd}": dict(mel=name, enc="gap2", seed=sd, prompt=X.PROMPT, mode=None, neg=X.NEG2, i2i=None)
          for sd in range(a.seeds)}
    X.generate(M, CS)
    X.segment(CS)
    res = {}
    for k in CS:
        dec, _, _ = X.decode(k, notes, steps, "gap2", ground=True)
        r = X.score(notes, steps, "gap2", dec)
        r["corr_own"] = C.envelope_corr(r["env"], r["env_in"])
        res[k] = dict(r, decoded=dec)
        print(f"  {k}: contour r {r['corr_own']:.2f}, notes found {r['recall']:.0%}, pitch exact {r['pitch_exact']:.0%}, "
              f"{r['n_out']} buildings for {r['n_in']} notes")
    k0 = next(iter(CS))
    dec = res[k0]["decoded"]
    C.save_wav(out / f"{name}_decoded.wav", synth([dict(midi=int(round(d["midi"])), onset=int(round(d["onset"])),
                                                        dur=max(1, int(round(d["dur"]))), layer=2) for d in dec]))

    fig = plt.figure(figsize=(20, 3.2 + 2.6 * len(CS)))
    gs = fig.add_gridspec(1 + len(CS), 3, height_ratios=[1.2] + [1] * len(CS))
    ax = fig.add_subplot(gs[0, :2])
    t = np.arange(len(midi_track)) * HOP / SR + a.start
    ax.plot(t, midi_track, ".", ms=2, color="#9aa5b1", label="pitch track (YIN)")
    t0 = a.start + np.nanargmax(~np.isnan(midi_track)) * HOP / SR
    for n in notes:
        ax.plot([t0 + n["onset"] * STEP_S, t0 + (n["onset"] + n["dur"]) * STEP_S], [n["midi"]] * 2, color="#1d3557", lw=4)
    ax.set_ylim(lo - 4, hi + 4)
    ax.set_xlabel("seconds")
    ax.set_ylabel("MIDI")
    ax.set_title(f"{path.name}: notes extracted from the audio ({len(notes)})", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    a2 = fig.add_subplot(gs[0, 2])
    a2.imshow(X.silhouette(notes, steps, "gap2"), cmap="gray")
    a2.set_title("melody as silhouette", fontsize=10)
    a2.axis("off")
    for i, k in enumerate(CS, 1):
        r = res[k]
        b = fig.add_subplot(gs[i, 0])
        b.imshow(Image.open(out / f"{k}.png"))
        b.set_title(f"ControlNet output (seed {i - 1})", fontsize=10)
        b.axis("off")
        b = fig.add_subplot(gs[i, 1])
        b.imshow(X.overlay(k, r))
        b.set_title(f"read back: {r['n_out']} buildings for {r['n_in']} notes", fontsize=10)
        b.axis("off")
        X.roll(fig.add_subplot(gs[i, 2]), notes, r["decoded"], steps,
               f"extracted (blue) vs read back (orange)  contour r {r['corr_own']:.2f}, pitch exact {r['pitch_exact']:.0%}")
    fig.tight_layout()
    fig.savefig(out / f"fig_{name}.png", dpi=80)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
