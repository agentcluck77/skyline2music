"""v3 -> v4: the same outline-tracing lead, arranged as music (phrases, chords + bass, a beat, a mode and tempo per
photo). Then: are the cities more distinct, and does each melody still match its own skyline?

Run after `experiments/iter2.py extract`:
    .venv/bin/python experiments/melody_v4.py            # audio, midi, notes, figures, stats (seconds)
    .venv/bin/python experiments/melody_v4.py roundtrip  # v3 vs v4 lead lines through ControlNet + SAM3 (~10 min)
Add --heldout (or --heldout2) to either command to run the frozen settings on data/heldout/ (data/heldout2/)
instead of the 4 tuning photos (outputs get a _heldout / _heldout2 suffix; nothing is tuned on them).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from s2m import core as C
import iter2

IT = iter2.IT
SPLIT = next((a[2:] for a in sys.argv[1:] if a in ("--heldout", "--heldout2")), "tune")
TAG = "" if SPLIT == "tune" else "_" + SPLIT
NM = "C C# D Eb E F F# G Ab A Bb B".split()
ROMAN = "I II III IV V VI VII".split()
BINS = 200


def nname(m):
    return NM[m % 12] + str(m // 12 - 1)


def load(city):
    masks, scores, depth, img = iter2.load_city(city)
    H, W = masks.shape[1:]
    kept, _ = C.select_buildings(masks, scores, depth, dedupe="contain")
    C.add_depth_uncertainty(kept, masks, np.load(C.OUT / "depth" / f"{city}_tta.npy"))
    layer, _ = C.depth_layers(kept, "adaptive")
    return masks, img, kept, layer, H, W


def melody_line(notes):
    lead = [n for n in notes if n.get("role") == "lead"]
    return lead or notes  # v2 has no lead/accompaniment split: every note is melody


def melody_curve(notes):
    """Pitch of the melody over normalised time (what a listener hears left to right); rests = lowest - 2."""
    line = melody_line(notes)
    end = max(n["onset"] + n["dur"] for n in line)
    t = (np.arange(BINS) + .5) / BINS * end
    out = np.full(BINS, np.nan)
    for n in line:
        on = (t >= n["onset"]) & (t < n["onset"] + n["dur"])
        out[on] = np.fmax(out[on], n["midi"])
    return np.where(np.isnan(out), np.nanmin(out) - 2, out)


def skyline_curve(kept, masks, H, W):
    """Height of the skyline's top edge over normalised x (sky = 0)."""
    base = np.percentile([b["bottom"] for b in kept], 90)
    union = np.any(masks[[b["i"] for b in kept]], 0)
    top = np.where(union.any(0), union.argmax(0), H)
    h = np.clip(base - top, 0, None)
    return np.array([c.mean() for c in np.array_split(h, BINS)])


def pc_profile(notes):
    v = np.zeros(12)
    for n in notes:
        v[n["midi"] % 12] += n["dur"]
    return v / v.sum()


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def rank_corr(a, b):  # Spearman: one held tall peak can't dominate it
    return corr(np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float))


def build():
    rows, stats = [], []
    for city in iter2.cities(SPLIT):
        masks, img, kept, layer, H, W = load(city)
        v2 = C.build_notes(kept, H, W, layer)
        v3 = C.build_notes_v3(kept, masks, H, W, layer)
        v4, meta = C.build_notes_v4(kept, masks, H, W, layer, img)
        C.save_wav(IT / f"{city}_v4.wav", C.render_notes(v4, W, meta["step_s"]))
        C.save_midi(IT / f"{city}_v4.mid", v4, bpm=meta["bpm"])
        C.save_json(IT / f"{city}_v4_notes.json", dict(H=H, W=W, meta=meta, notes=v4))
        if SPLIT != "tune":  # melody_v3.py only covers the tuning photos; the round trip needs these
            C.save_json(IT / f"{city}_v3_notes.json", dict(H=H, W=W, n_steps=C.N_STEPS, step_s=C.STEP_S, notes=v3))
            C.save_wav(IT / f"{city}_v3.wav", C.render_notes(v3, W))
        naive = C.naive_curve(kept, masks, H, W)
        rows.append(dict(city=city, v2=v2, v3=v3, v4=v4, meta=meta, sky=skyline_curve(kept, masks, H, W),
                         naive=np.array([c.mean() for c in np.array_split(naive, BINS)])))
        lead = sorted((n for n in v4 if n["role"] == "lead"), key=lambda n: n["onset"])
        l3 = sorted((n for n in v3 if n["role"] == "lead"), key=lambda n: n["onset"])
        stats.append(dict(
            city=city, mode=meta["mode"], bpm=meta["bpm"], sky_saturation=round(meta["sky_saturation"], 3),
            luminance=round(meta["luminance"], 3),
            jaggedness=round(meta["jaggedness"], 3), bars=meta["n_bars"], phrases=meta["n_phrases"],
            seconds_v3=round(max(n["onset"] + n["dur"] for n in v3) * C.STEP_S, 1),
            seconds_v4=round(meta["total_steps"] * meta["step_s"], 1),
            chords=" ".join(ROMAN[d] for d in meta["chords"]),
            lead_notes=len(lead), passing_notes=sum(1 for n in lead if n.get("passing")),
            on_beat_v3=round(float(np.mean([n["onset"] % 2 == 0 for n in l3])), 2),
            on_beat_v4=round(float(np.mean([n["onset"] % 2 == 0 for n in lead])), 2),
            phrase_end_on_chord_root=round(float(np.mean([
                (n["midi"] - meta["tonic"]) % 12 == C.MODES[meta["mode"]][meta["chords"][n["onset"] // C.BAR]] % 12
                for n in lead if n.get("phrase_end")])), 2),
            range_v4=f"{nname(min(n['midi'] for n in lead))}-{nname(max(n['midi'] for n in lead))}",
            landmarks=[nname(n["midi"]) for n in lead if n.get("landmark")]))

    # ---------------- E1: are the cities more different from each other?  (pitch-class profile, all voices)
    names = [r["city"] for r in rows]
    pairs = [(i, j) for i in range(len(rows)) for j in range(i + 1, len(rows))]
    dist = {}
    for v in ("v2", "v3", "v4"):
        P = [pc_profile(r[v]) for r in rows]
        dist[v] = float(np.mean([1 - P[i] @ P[j] / np.linalg.norm(P[i]) / np.linalg.norm(P[j]) for i, j in pairs]))

    # ---------------- E2: does each melody still match its own skyline?  (computer version of the matching test)
    match = {}
    for v in ("naive", "v2", "v3", "v4"):
        M = np.array([[corr(r["naive"] if v == "naive" else melody_curve(r[v]), s["sky"]) for s in rows] for r in rows])
        own = np.diag(M)
        wins = [M[i, i] > M[i, j] for i in range(len(rows)) for j in range(len(rows)) if i != j]
        match[v] = dict(matrix=M.round(3).tolist(), own=float(own.mean()),
                        other=float(M[~np.eye(len(rows), dtype=bool)].mean()), pairwise=float(np.mean(wins)),
                        top1=float(np.mean(M.argmax(1) == np.arange(len(rows)))))
        S = np.array([[rank_corr(r["naive"] if v == "naive" else melody_curve(r[v]), s["sky"]) for s in rows] for r in rows])
        match[v].update(rank_own=float(np.diag(S).mean()), rank_other=float(S[~np.eye(len(rows), dtype=bool)].mean()),
                        rank_pairwise=float(np.mean([S[i, i] > S[i, j] for i in range(len(rows))
                                                     for j in range(len(rows)) if i != j])))
    # ---------------- E3: ablation - which v4 ingredient costs how much skyline match?
    abl = {}
    for off in ((), ("phrase_end",), ("landmark",), ("snap",), ("passing",), ("beat",),
                ("phrase_end", "landmark", "snap", "passing", "beat")):
        Ms = []
        for r in rows:
            masks, img, kept, layer, H, W = load(r["city"])
            Ms.append(melody_curve(C.build_notes_v4(kept, masks, H, W, layer, img, off=off)[0]))
        M = np.array([[corr(m, s["sky"]) for s in rows] for m in Ms])
        abl["-".join(off) or "full v4"] = dict(
            own=float(np.diag(M).mean()),
            pairwise=float(np.mean([M[i, i] > M[i, j] for i in range(len(rows)) for j in range(len(rows)) if i != j])))
    C.save_json(IT / f"melody_v4_stats{TAG}.json", dict(cities=stats, pc_distance=dist, skyline_match=match, ablation=abl))

    print(f"{'city':11s} {'sky sat':>7s} {'mode':10s} {'bpm':>3s} {'bars':>4s} {'phr':>3s} {'secs':>9s} {'on-beat':>9s}  chords")
    for s in stats:
        print(f"{s['city']:11s} {s['sky_saturation']:>7.2f} {s['mode']:10s} {s['bpm']:>3d} {s['bars']:>4d} {s['phrases']:>3d} "
              f"{s['seconds_v3']:>4.1f}>{s['seconds_v4']:<4.1f} {s['on_beat_v3']:.2f}>{s['on_beat_v4']:.2f}  {s['chords']}")
    print("\nE1 mean pairwise pitch-class distance between cities (0 = same notes):",
          "  ".join(f"{v} {d:.3f}" for v, d in dist.items()))
    print(f"\nE2 melody vs skyline contour, {len(rows)} {SPLIT} cities (chance: pairwise 50%, top-1 {1 / len(rows):.0%})")
    print(f"{'':6s} {'own':>5s} {'other':>6s} {'pairwise':>8s} {'top-1':>6s}   rank corr: {'own':>5s} {'other':>6s} {'pairwise':>8s}")
    for v, m in match.items():
        print(f"{v:6s} {m['own']:>5.2f} {m['other']:>6.2f} {m['pairwise']:>8.0%} {m['top1']:>6.0%}   "
              f"{'':11s}{m['rank_own']:>5.2f} {m['rank_other']:>6.2f} {m['rank_pairwise']:>8.0%}")
    print("\nE3 ablation (v4 with one ingredient off): contour corr with own skyline / pairwise")
    for k, m in abl.items():
        print(f"  {k:45s} {m['own']:.2f}  {m['pairwise']:.0%}")
    print("  per city own corr  v3:", np.diag(np.array(match["v3"]["matrix"])).round(2),
          " v4:", np.diag(np.array(match["v4"]["matrix"])).round(2))
    figure(rows, match, names)


def roll(ax, notes, step_s, v4meta=None):
    for n in notes:
        role = n.get("role", "lead")
        t0, d = n["onset"] * step_s, n["dur"] * step_s
        if role == "pad":
            ax.barh(n["midi"], d, left=t0, height=.9, color="#e9ecf2", lw=0)
        elif role == "bass":
            ax.barh(n["midi"], d, left=t0, height=.9, color="#8d6e63", edgecolor="k", lw=.3)
        elif role == "acc":
            ax.barh(n["midi"], d, left=t0, height=.5, color="#b8c2cf", edgecolor="k", lw=.3)
        else:
            col = "#e4572e" if n.get("landmark") else "#7a8fb0" if n.get("passing") else "#1d3557"
            ax.barh(n["midi"], d, left=t0, height=.9, color=col, edgecolor="k", lw=.3)
    if v4meta:
        for b, d in enumerate(v4meta["chords"]):
            x = b * C.BAR * step_s
            ax.axvline(x, c="#c7c7cc", lw=.6, zorder=0)
            ax.text(x + .05, 88, ROMAN[d], fontsize=7, color="#6e6e73", va="top")
    ax.set_ylim(34, 90)
    ax.set_yticks([36, 48, 60, 72, 84], ["C2", "C3", "C4", "C5", "C6"])


def figure(rows, match, names):
    fig = plt.figure(figsize=(15, 4.4 * len(rows) + 4))
    gs = fig.add_gridspec(2 * len(rows) + 1, 1, height_ratios=[1, 1.15] * len(rows) + [1.6], hspace=.6)
    tmax = max(max(max(n["onset"] + n["dur"] for n in r["v3"]) * C.STEP_S, r["meta"]["total_steps"] * r["meta"]["step_s"])
               for r in rows) + .5
    for k, r in enumerate(rows):
        m = r["meta"]
        a = fig.add_subplot(gs[2 * k])
        roll(a, r["v3"], C.STEP_S)
        a.set_title(f"{r['city']}  v3: C major pentatonic, 120 bpm, no chords", loc="left", fontsize=10)
        b = fig.add_subplot(gs[2 * k + 1])
        roll(b, r["v4"], m["step_s"], m)
        b.set_title(f"{r['city']}  v4: C {m['mode']}, {m['bpm']} bpm, {m['n_phrases']} phrases  (lead dark, "
                    f"passing notes light, landmark orange, bass brown, chord pad shaded)", loc="left", fontsize=10)
        for ax in (a, b):
            ax.set_xlim(0, tmax)
        b.set_xlabel("seconds")
    sub = gs[-1].subgridspec(1, 4, wspace=.35)
    for i, v in enumerate(("naive", "v2", "v3", "v4")):
        ax = fig.add_subplot(sub[i])
        M = np.array(match[v]["matrix"])
        ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu_r")
        for y in range(len(names)):
            for x in range(len(names)):
                ax.text(x, y, f"{M[y, x]:.2f}", ha="center", va="center", fontsize=8 if len(names) <= 6 else 5)
        ax.set_xticks(range(len(names)), names, rotation=30, fontsize=8)
        ax.set_yticks(range(len(names)), names if i == 0 else [], fontsize=8)
        ax.set_title(f"{v}: own {match[v]['own']:.2f} vs other {match[v]['other']:.2f}\n"
                     f"pairwise {match[v]['pairwise']:.0%}", fontsize=9)
        if i == 0:
            ax.set_ylabel("melody")
        ax.set_xlabel("skyline")
    fig.savefig(IT / f"fig_melody_v4{TAG}.png", dpi=95, bbox_inches="tight")
    plt.close(fig)


# ============================================================ round trip: v3 vs v4 lead lines through ControlNet
def roundtrip():
    iter2.GEN = IT / "gen_v34"
    iter2.GEN.mkdir(exist_ok=True)
    iter2.SCALES, iter2.SEEDS = [1.0], [0, 1]
    cases = {}
    for city in iter2.cities(SPLIT):
        for v in ("v3", "v4"):
            notes = [n for n in json.load(open(IT / f"{city}_{v}_notes.json"))["notes"] if n.get("role") == "lead"]
            steps = max(n["onset"] + n["dur"] for n in notes)
            cases[f"{city}_{v}"] = (notes, steps, min(n["midi"] for n in notes), max(n["midi"] for n in notes))
    iter2.generate(cases)
    iter2.extract_generated(cases)
    out = {}
    for v in ("v3", "v4"):
        names = [k for k in cases if k.endswith(v)]
        env_in = {k: C.envelope_from_spans(C.spans_from_notes(*cases[k])) for k in names}
        R = []
        for k in names:
            for sd in iter2.SEEDS:
                z = np.load(iter2.gen_path(k, 1.0, sd).with_suffix(".npz"))
                kept = C.select_buildings(z["masks"], z["scores"], None, top_cut=0.85, dedupe="contain")[0] \
                    if len(z["masks"]) else []
                env = C.envelope_from_spans(C.spans_from_buildings(kept, C.CH, C.CW) if kept else [])
                cr = {j: C.envelope_corr(env, env_in[j]) for j in names}
                R.append(dict(case=k, seed=sd, corr_own=cr[k], top1=max(cr, key=cr.get) == k,
                              pairwise=float(np.mean([cr[k] > cr[j] for j in names if j != k]))))
        out[v] = dict(results=R, **{m: float(np.mean([r[m] for r in R])) for m in ("corr_own", "top1", "pairwise")})
        print(f"{v}: contour corr own {out[v]['corr_own']:.2f}  top-1 ({len(names)}-way) {out[v]['top1']:.0%}  "
              f"pairwise {out[v]['pairwise']:.0%}  (n={len(R)})")
    C.save_json(IT / f"roundtrip_v34{TAG}.json", out)


if __name__ == "__main__":
    roundtrip() if "roundtrip" in sys.argv[1:] else build()
