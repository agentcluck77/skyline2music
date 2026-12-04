"""Iteration-2 experiments for the second check-in.

  E1  containment dedupe   - drop building parts / group masks that IoU-NMS misses
  E2  adaptive depth layers - only as many layers as the depth map can separate, split at natural breaks
  E3  round-trip score     - melody -> silhouette -> ControlNet image -> SAM3 -> melody, compared with
                             the input; plus an automatic version of the "match melody to skyline" test

Usage (from the repo root):  .venv/bin/python experiments/iter2.py [extract|layers|roundtrip|all]
Every stage caches its outputs under outputs/, so re-running only redoes what is missing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from s2m import core as C

IT = C.OUT / "iter2"
GEN = IT / "gen"
for d in (C.OUT / "depth", C.OUT / "masks", IT, GEN):
    d.mkdir(parents=True, exist_ok=True)


# ============================================================ stage 0: depth + SAM3 masks (= notebook 01)
def extract():
    images = C.city_images()
    todo = [n for n in images if not (C.OUT / "depth" / f"{n}_tta.npy").exists()]
    if todo:
        pipe = C.load_depth()
        for n in todo:
            views = C.run_depth_tta(pipe, images[n])
            np.save(C.OUT / "depth" / f"{n}.npy", views[0])
            np.save(C.OUT / "depth" / f"{n}_tta.npy", views)
            print("depth (3 views)", n)
        del pipe
        C.free()
    todo = [n for n in images if not (C.OUT / "masks" / f"{n}.npz").exists()]
    if todo:
        proc, sam = C.load_sam3()
        for n in todo:
            seg = C.run_sam3(proc, sam, images[n])
            np.savez_compressed(C.OUT / "masks" / f"{n}.npz", **seg)
            print(f"sam3 {n}: {len(seg['masks'])} instances")
        del proc, sam
        C.free()


def load_city(name):
    z = np.load(C.OUT / "masks" / f"{name}.npz")
    depth = np.load(C.OUT / "depth" / f"{name}.npy")
    H, W = z["masks"].shape[1:]
    img = C.city_paths()[name]
    return z["masks"], z["scores"], depth, Image.open(img).convert("RGB").resize((W, H))


def cities(split="tune"):
    """Cities with extracted masks. Default = the 4 tuning photos, so every existing experiment is unchanged;
    split="heldout" / "heldout2" for data/heldout/ / data/heldout2/, "all" for every folder."""
    have = {p.stem for p in (C.OUT / "masks").glob("*.npz")}
    return sorted(have & set(C.city_paths(split)))


# ============================================================ E1 + E2
def tint(img, masks, notes, dropped=(), drop_color=None):
    out = np.asarray(img).astype(float)
    for f in dropped:
        m = masks[f["i"]]
        if drop_color is None:
            out[m] = .5 * out[m] + .5 * 128
        else:
            out[m] = .35 * out[m] + .65 * np.array(drop_color)
    for n in notes:
        m = masks[n["mask"]]
        c = np.array(matplotlib.colors.to_rgb(C.LAYERS[n["layer"]]["color"])) * 255
        out[m] = .45 * out[m] + .55 * c
    return out.astype(np.uint8)


def layers():
    rows, table = [], []
    for name in cities():
        masks, scores, depth, img = load_city(name)
        H, W = masks.shape[1:]
        # v1 = notebook 02; v2 = containment dedupe + adaptive layers
        k1, d1 = C.select_buildings(masks, scores, depth, dedupe="iou")
        l1, _ = C.depth_layers(k1, "tertile")
        n1 = C.build_notes(k1, H, W, l1)
        k2, d2 = C.select_buildings(masks, scores, depth, dedupe="contain")
        C.add_depth_uncertainty(k2, masks, np.load(C.OUT / "depth" / f"{name}_tta.npy"))
        l2, info = C.depth_layers(k2, "adaptive")
        _, info_wobble = C.depth_layers([{k: v for k, v in b.items() if k != "depth_unc"} for b in k2], "adaptive")
        n2 = C.build_notes(k2, H, W, l2)

        for tag, notes in (("v1", n1), ("v2", n2)):
            C.save_wav(IT / f"{name}_{tag}.wav", C.render_notes(notes, W))
        C.save_midi(IT / f"{name}_v2.mid", n2)
        C.save_json(IT / f"{name}_v2_notes.json", dict(H=H, W=W, n_steps=C.N_STEPS, step_s=C.STEP_S, notes=n2))
        C.save_json(IT / f"{name}_v1_notes.json", dict(H=H, W=W, n_steps=C.N_STEPS, step_s=C.STEP_S, notes=n1))

        why = lambda ds, r: sum(f["reason"] == r for f in ds)
        table.append(dict(city=name, notes_v1=len(n1), notes_v2=len(n2), parts=why(d2, "part"),
                          groups=why(d2, "group"), layers_v2=info["k"], depth_range=info["spread"],
                          depth_noise=info["noise"], range_over_noise=info["ratio"],
                          wobble=info_wobble["noise"], range_over_wobble=info_wobble["ratio"],
                          layers_if_wobble=info_wobble["k"]))
        rows.append(dict(name=name, img=img, masks=masks, n1=n1, n2=n2, k2=k2, l2=l2, d2=d2, info=info, H=H, W=W))

    # ---------------- figure: layers before / after
    fig, ax = plt.subplots(len(rows), 3, figsize=(19, 3.3 * len(rows)), squeeze=False,
                           gridspec_kw=dict(width_ratios=[1, 1, .8]))
    for r, R in enumerate(rows):
        inf = R["info"]
        ax[r, 0].imshow(tint(R["img"], R["masks"], R["n1"]))
        ax[r, 0].set_title(f"{R['name']}: before (always 3 equal-count layers)")
        ax[r, 1].imshow(tint(R["img"], R["masks"], R["n2"], [f for f in R["d2"] if f["reason"] in ("part", "group")], (255, 0, 255)))
        ax[r, 1].set_title(f"after: {inf['k']} layer(s); magenta = removed part/group masks")
        d = np.array([b["depth"] for b in R["k2"]])
        rng = np.random.default_rng(0)
        for l in np.unique(R["l2"]):
            s = R["l2"] == l
            ax[r, 2].scatter(d[s], rng.uniform(-1, 1, s.sum()), c=C.LAYERS[l]["color"], s=28, edgecolor="k", lw=.3,
                             label=C.LAYERS[l]["name"])
        lo, hi = np.percentile(d, 5), np.percentile(d, 95)
        ax[r, 2].annotate("", (hi, 1.45), (lo, 1.45), arrowprops=dict(arrowstyle="<->"))
        ax[r, 2].text((lo + hi) / 2, 1.6, "range across buildings", ha="center", fontsize=8)
        mid = np.median(d)
        ax[r, 2].plot([mid - C.LAYER_TAU * inf["noise"] / 2, mid + C.LAYER_TAU * inf["noise"] / 2], [-1.45, -1.45],
                      lw=4, c="#555")
        ax[r, 2].text(mid, -1.85, "min. separation between layers (2x model disagreement)", ha="center", fontsize=8)
        ax[r, 2].set_ylim(-2.2, 2.0)
        ax[r, 2].set_yticks([])
        ax[r, 2].set_xlabel("building depth (1 = closest)")
        ax[r, 2].set_title(f"range / disagreement = {inf['ratio']:.1f}  ->  {inf['k']} layer(s)")
        ax[r, 2].legend(fontsize=8, loc="upper left")
        for a in ax[r, :2]:
            a.axis("off")
    plt.tight_layout()
    fig.savefig(IT / "fig_layers_before_after.png", dpi=110)
    plt.close(fig)

    # ---------------- figure: piano rolls before / after
    fig, ax = plt.subplots(len(rows), 2, figsize=(16, 2.4 * len(rows)), squeeze=False, sharey=True)
    for r, R in enumerate(rows):
        for c, (tag, notes) in enumerate((("before", R["n1"]), ("after", R["n2"]))):
            for n in notes:
                ax[r, c].barh(n["midi"], n["dur"], left=n["onset"], height=.9, color=C.LAYERS[n["layer"]]["color"],
                              edgecolor="k", lw=.3)
            ax[r, c].set_xlim(0, max(x["onset"] + x["dur"] for x in notes))
            ax[r, c].set_title(f"{R['name']} {tag}: {len(notes)} notes, {len({n['layer'] for n in notes})} layer(s)", fontsize=10)
        ax[r, 0].set_ylabel("MIDI")
    plt.tight_layout()
    fig.savefig(IT / "fig_pianoroll_before_after.png", dpi=110)
    plt.close(fig)

    C.save_json(IT / "layers_table.json", table)
    print(f"{'city':10s} {'notes v1->v2':>12s} {'parts':>5s} {'groups':>6s} {'range':>6s} {'disagree':>8s} "
          f"{'ratio':>6s} {'layers':>6s} | {'wobble':>6s} {'ratio':>6s} {'layers':>6s}")
    for t in table:
        print(f"{t['city']:10s} {t['notes_v1']:>5d} -> {t['notes_v2']:<4d} {t['parts']:>5d} {t['groups']:>6d} "
              f"{t['depth_range']:>6.3f} {t['depth_noise']:>8.4f} {t['range_over_noise']:>6.1f} {t['layers_v2']:>6d} | "
              f"{t['wobble']:>6.4f} {t['range_over_wobble']:>6.1f} {t['layers_if_wobble']:>6d}")
    return table


# ============================================================ E3: round trip
PROMPT = ("photo of a city skyline at dusk, tall glass skyscrapers, clear sky, calm water in the foreground, "
          "sharp focus, high quality")
NEG = "lowres, blurry, text, watermark, people, close-up"
SEEDS = [0, 1]
SCALES = [0.6, 1.0, 1.4]  # controlnet_conditioning_scale
ODE = [(64, 2), (64, 2), (65, 2), (67, 2), (67, 2), (65, 2), (64, 2), (62, 2), (60, 2), (60, 2), (62, 2), (64, 2),
       (64, 3), (62, 1), (62, 4)]


def roundtrip_cases():
    """Same inputs as notebook 03: one melody per city (notebook-02 notes) + Ode to Joy."""
    cases = {}
    for city in cities():
        notes = json.load(open(IT / f"{city}_v1_notes.json"))["notes"]
        steps = max(n["onset"] + n["dur"] for n in notes)
        cases[city] = (notes, steps, min(n["midi"] for n in notes), max(n["midi"] for n in notes))
    ode, t = [], 0
    for i, (m, du) in enumerate(ODE):
        ode.append(dict(midi=m, onset=t, dur=du, layer=1 + i % 2))
        t += du
    cases["ode_to_joy"] = (ode, t, 60, 67)
    return cases


def gen_path(case, scale, seed):
    return GEN / f"{case}_cs{scale:.1f}_seed{seed}.png"


def generate(cases):
    todo = [(k, s, sd) for k in cases for s in SCALES for sd in SEEDS if not gen_path(k, s, sd).exists()]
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

    dtype = torch.float16 if C.DEVICE in ("cuda", "mps") else torch.float32
    pipe = make(dtype)
    import time

    for i, (k, s, sd) in enumerate(todo):
        notes, steps, lo, hi = cases[k]
        ctrl = C.control_from_silhouette(C.silhouette(notes, steps, lo, hi))
        cimg = Image.fromarray(np.stack([ctrl] * 3, -1))
        t0 = time.time()
        while True:
            g = torch.Generator("cpu").manual_seed(sd)
            im = pipe(PROMPT, image=cimg, negative_prompt=NEG, num_inference_steps=25, guidance_scale=7.5,
                      controlnet_conditioning_scale=s, width=C.CW, height=C.CH, generator=g).images[0]
            if np.asarray(im).mean() > 3 or dtype == torch.float32:
                break
            print("  fp16 gave a black image; switching to fp32")  # known MPS fp16 failure mode
            del pipe
            C.free()
            dtype = torch.float32
            pipe = make(dtype)
        im.save(gen_path(k, s, sd))
        print(f"  gen {i + 1}/{len(todo)} {k} cs={s} seed={sd} ({time.time() - t0:.1f}s)")
    del pipe
    C.free()


def extract_generated(cases):
    todo = [gen_path(k, s, sd) for k in cases for s in SCALES for sd in SEEDS
            if not gen_path(k, s, sd).with_suffix(".npz").exists()]
    if not todo:
        return
    proc, sam = C.load_sam3()
    for p in todo:
        seg = C.run_sam3(proc, sam, Image.open(p).convert("RGB"))
        np.savez_compressed(p.with_suffix(".npz"), **seg)
    del proc, sam
    C.free()


def roundtrip():
    cases = roundtrip_cases()
    generate(cases)
    extract_generated(cases)
    names = list(cases)
    env_in = {k: C.envelope_from_spans(C.spans_from_notes(*cases[k])) for k in names}
    spans_in = {k: C.spans_from_notes(*cases[k]) for k in names}
    sil_in = {k: C.silhouette(*cases[k]) > 0 for k in names}

    results = []
    for k in names:
        for s in SCALES:
            for sd in SEEDS:
                z = np.load(gen_path(k, s, sd).with_suffix(".npz"))
                masks, scores = z["masks"], z["scores"]
                H, W = C.CH, C.CW
                if len(masks):
                    kept, _ = C.select_buildings(masks, scores, None, top_cut=0.85, dedupe="contain")
                else:
                    kept = []
                spans = C.spans_from_buildings(kept, H, W) if kept else []
                env = C.envelope_from_spans(spans)
                union = np.any(masks[[b["i"] for b in kept]], 0) if kept else np.zeros((H, W), bool)
                corr = {j: C.envelope_corr(env, env_in[j]) for j in names}
                iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
                results.append(dict(
                    case=k, scale=s, seed=sd, n_out=len(kept), corr_own=corr[k],
                    corr_others=float(np.mean([corr[j] for j in names if j != k])),
                    top1=max(corr, key=corr.get) == k,
                    pairwise=float(np.mean([corr[k] > corr[j] for j in names if j != k])),
                    iou_own=iou(union, sil_in[k]),
                    iou_others=float(np.mean([iou(union, sil_in[j]) for j in names if j != k])),
                    corr_row=[corr[j] for j in names], env=env.tolist(), kept_idx=[b["i"] for b in kept],
                    **{f"note_{m}": v for m, v in C.note_f1(spans_in[k], spans).items()},
                ))
    C.save_json(IT / "roundtrip_results.json", dict(cases=names, scales=SCALES, seeds=SEEDS, results=results))
    summarize_roundtrip(names, cases, env_in, results)
    return results


def summarize_roundtrip(names, cases, env_in, results):
    print(f"\n{'scale':>5s} {'IoU own':>8s} {'IoU other':>9s} {'corr own':>8s} {'corr other':>10s} "
          f"{'note F1':>7s} {'top-1 (5-way)':>13s} {'pairwise':>8s}")
    by_scale = {}
    for s in SCALES:
        R = [r for r in results if r["scale"] == s]
        m = lambda key: float(np.mean([r[key] for r in R]))
        by_scale[s] = {key: m(key) for key in ("iou_own", "iou_others", "corr_own", "corr_others", "note_f1", "top1", "pairwise")}
        b = by_scale[s]
        print(f"{s:>5.1f} {b['iou_own']:>8.2f} {b['iou_others']:>9.2f} {b['corr_own']:>8.2f} {b['corr_others']:>10.2f} "
              f"{b['note_f1']:>7.2f} {b['top1']:>13.0%} {b['pairwise']:>8.0%}")
    print(f"chance: top-1 = {1 / len(names):.0%}, pairwise = 50%")
    C.save_json(IT / "roundtrip_summary.json", by_scale)

    # ---------------- figure: per-case round trip at the middle scale, seed 0
    s0 = 1.0
    fig, ax = plt.subplots(len(names), 4, figsize=(22, 2.9 * len(names)), squeeze=False,
                           gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
    for r, k in enumerate(names):
        res = next(x for x in results if x["case"] == k and x["scale"] == s0 and x["seed"] == 0)
        gp = gen_path(k, s0, 0)
        gen = np.asarray(Image.open(gp).convert("RGB")).astype(float)
        masks = np.load(gp.with_suffix(".npz"))["masks"]
        rng = np.random.default_rng(1)
        ov = gen.copy()
        for i in res["kept_idx"]:
            ov[masks[i]] = .45 * ov[masks[i]] + .55 * rng.integers(40, 255, 3)
        ax[r, 0].imshow(C.silhouette(*cases[k]), cmap="gray")
        ax[r, 0].set_title(f"{k}: melody as silhouette")
        ax[r, 1].imshow(gen.astype(np.uint8))
        ax[r, 1].set_title(f"ControlNet output (scale {s0}, seed 0)")
        ax[r, 2].imshow(ov.astype(np.uint8))
        ax[r, 2].set_title(f"SAM3 on the output: {res['n_out']} buildings")
        x = np.linspace(0, 1, C.ENV_BINS)
        ax[r, 3].step(x, env_in[k], where="mid", c="k", lw=1.6, label="input melody")
        ax[r, 3].step(x, np.array(res["env"]), where="mid", c="#e4572e", lw=1.2, label="melody read back")
        ax[r, 3].set_ylim(-.05, 1.05)
        ax[r, 3].set_title(f"contour corr {res['corr_own']:.2f} (vs other melodies {res['corr_others']:.2f}), "
                           f"note F1 {res['note_f1']:.2f}", fontsize=10)
        ax[r, 3].legend(fontsize=8, loc="upper right")
        ax[r, 3].set_yticks([])
        for a in ax[r, :3]:
            a.axis("off")
    plt.tight_layout()
    fig.savefig(IT / "fig_roundtrip.png", dpi=100)
    plt.close(fig)

    # ---------------- figure: confusion matrix + scale sweep
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    M = np.array([[np.mean([r["corr_row"][j] for r in results if r["case"] == k and r["scale"] == s0])
                   for j in range(len(names))] for k in names])
    im = ax[0].imshow(M, cmap="viridis", vmin=min(0, M.min()), vmax=1)
    ax[0].set_xticks(range(len(names)), names, rotation=30)
    ax[0].set_yticks(range(len(names)), names)
    ax[0].set_xlabel("input melody")
    ax[0].set_ylabel("melody read back from the generated image")
    for i in range(len(names)):
        for j in range(len(names)):
            ax[0].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w" if M[i, j] < .6 else "k")
    ax[0].set_title(f"contour correlation (scale {s0}, mean of {len(SEEDS)} seeds)")
    plt.colorbar(im, ax=ax[0], fraction=.046)
    for key, lab, c in (("iou_own", "silhouette IoU", "#4c78a8"), ("corr_own", "contour corr", "#e4572e"),
                        ("note_f1", "note F1", "#f2a541"), ("pairwise", "pairwise match acc.", "#54a24b")):
        ys = [np.mean([r[key] for r in results if r["scale"] == s]) for s in SCALES]
        ax[1].plot(SCALES, ys, "o-", c=c, label=lab)
    ax[1].axhline(.5, ls=":", c="#54a24b", lw=1)
    ax[1].set_xlabel("ControlNet conditioning scale")
    ax[1].set_ylim(0, 1.02)
    ax[1].legend()
    ax[1].set_title("how closely the generated skyline follows the melody")
    plt.tight_layout()
    fig.savefig(IT / "fig_roundtrip_summary.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    print("device:", C.DEVICE, "| root:", C.ROOT)
    if stage in ("extract", "all"):
        extract()
    if stage in ("layers", "all"):
        layers()
    if stage in ("roundtrip", "all"):
        roundtrip()
