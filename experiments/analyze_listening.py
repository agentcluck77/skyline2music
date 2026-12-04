"""Score the listening test (outputs/listening/test.html, built by make_listening_test.py).

Every participant ends the test with one JSON line. Collect them in a text file, one per line (blank lines and
lines starting with # are ignored; extra text around a line is fine, so lines pasted from a chat work too):
    data/listening/responses.jsonl          (default; data/ is gitignored, so responses stay off GitHub)

    .venv/bin/python experiments/analyze_listening.py [responses.jsonl]

Part 2 - matching (the proposal's "does the melody reflect the skyline", chance 50%):
  * trial level: correct / trials, exact one-sided binomial test against 50%, 95% Clopper-Pearson interval;
  * participant level: how many participants scored above 50% (sign test). Trials from one person are not
    independent, so this is the safer number to quote when the two disagree;
  * the same for "held-out only" trials (both photos from data/heldout/ or data/heldout2/), which no setting was
    tuned on.
Part 1 - musicality ("does it sound like music", ours vs the naive pixel-height sweep, 1-5):
  * mean rating of each, and a one-sided Wilcoxon signed-rank test on each participant's mean (ours - naive).
Responses from different melody versions (v3 pilot vs v4) are scored separately, never pooled.
Writes outputs/listening/analysis.json and fig_listening.png.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from s2m import core as C

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else C.DATA / "listening" / "responses.jsonl"
LT = C.OUT / "listening"
SPLIT_OF = {c: sp for sp in ("tune", "heldout", "heldout2") for c in C.city_paths(sp)}


def load(path):
    """Participants, deduplicated (the same line pasted twice counts once)."""
    out, seen = [], set()
    for k, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.search(r"\{.*\}", line)
        try:
            r = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            r = None
        if not r or "p1" not in r or "p2" not in r:
            print(f"  skipped line {k}: not a test result")
            continue
        key = json.dumps(r, sort_keys=True)
        if key in seen:
            print(f"  skipped line {k}: duplicate")
            continue
        seen.add(key)
        for a in r["p1"]:  # the v3 pilot page did not record splits
            a.setdefault("split", SPLIT_OF.get(a["city"], "?"))
        for a in r["p2"]:
            a.setdefault("splits", [SPLIT_OF.get(c, "?") for c in a["photos"]])
        out.append(r)
    return out


def matching(people, keep):
    """keep(trial) -> bool picks the subset."""
    per = [[a["correct"] for a in r["p2"] if keep(a)] for r in people]
    per = [p for p in per if p]
    trials = [c for p in per for c in p]
    if not trials:
        return None
    k, n = int(sum(trials)), len(trials)
    bt = stats.binomtest(k, n, 0.5, alternative="greater")
    ci = stats.binomtest(k, n).proportion_ci(0.95)  # two-sided interval (the one-sided test's would end at 100%)
    acc = np.array([np.mean(p) for p in per])
    above, below = int((acc > 0.5).sum()), int((acc < 0.5).sum())
    sign_p = stats.binomtest(above, above + below, 0.5, alternative="greater").pvalue if above + below else 1.0
    return dict(correct=k, trials=n, accuracy=k / n, ci95=[ci.low, ci.high], p_binomial=bt.pvalue,
                participants=len(per), above_chance=above, below_chance=below, at_chance=len(per) - above - below,
                p_sign=sign_p, mean_participant_accuracy=float(acc.mean()))


def ratings(people, keep):
    trials = [a for r in people for a in r["p1"] if keep(a)]
    if not trials:
        return None
    diff = [np.mean([a["ours"] - a["naive"] for a in r["p1"] if keep(a)]) for r in people
            if any(keep(a) for a in r["p1"])]
    diff = np.array(diff)
    nz = diff[diff != 0]
    p = stats.wilcoxon(nz, alternative="greater").pvalue if len(nz) >= 1 else 1.0
    ours, naive = np.array([a["ours"] for a in trials]), np.array([a["naive"] for a in trials])
    return dict(trials=len(trials), participants=len(diff), ours_mean=float(ours.mean()), naive_mean=float(naive.mean()),
                ours_se=float(ours.std(ddof=1) / np.sqrt(len(ours))) if len(ours) > 1 else 0.0,
                naive_se=float(naive.std(ddof=1) / np.sqrt(len(naive))) if len(naive) > 1 else 0.0,
                ours_higher=int((ours > naive).sum()), tie=int((ours == naive).sum()), naive_higher=int((ours < naive).sum()),
                mean_diff=float(diff.mean()), p_wilcoxon=float(p))


def per_city(people):
    rows = {}
    for r in people:
        for a in r["p2"]:
            for c in a["photos"]:
                rows.setdefault(c, []).append(a["correct"])
    return {c: dict(split=SPLIT_OF.get(c, "?"), trials=len(v), accuracy=float(np.mean(v))) for c, v in sorted(rows.items())}


HELD = lambda a: all(s in ("heldout", "heldout2") for s in a["splits"])
SUBSETS = {"all": lambda a: True, "held-out only": HELD, "with a tuning city": lambda a: "tune" in a["splits"]}
RSUBSETS = {"all": lambda a: True, "held-out only": lambda a: a["split"] in ("heldout", "heldout2"),
            "tuning cities": lambda a: a["split"] == "tune"}


def pfmt(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def report(version, people):
    print(f"\n=== melody version {version}: {len(people)} participants")
    if len(people) < 5:
        print("  (fewer than 5 participants: treat every number below as a pilot)")
    M = {name: matching(people, f) for name, f in SUBSETS.items()}
    R = {name: ratings(people, f) for name, f in RSUBSETS.items()}
    print("\nPart 2 - matching (chance 50%)")
    print(f"  {'':20s} {'correct':>9s} {'acc':>5s}  {'95% CI':>13s}  {'binomial':>9s}   {'people >50% / <50%':>18s}  {'sign test':>9s}")
    for name, m in M.items():
        if m:
            print(f"  {name:20s} {m['correct']:>4d}/{m['trials']:<4d} {m['accuracy']:>5.0%}  "
                  f"[{m['ci95'][0]:.0%}, {m['ci95'][1]:.0%}]  {pfmt(m['p_binomial']):>9s}   "
                  f"{m['above_chance']:>9d} / {m['below_chance']:<6d}  {pfmt(m['p_sign']):>9s}")
    print("\nPart 1 - sounds like music (1-5)")
    print(f"  {'':20s} {'ours':>5s} {'naive':>6s}  {'ours higher / tie / naive higher':>32s}  {'Wilcoxon':>9s}")
    for name, r in R.items():
        if r:
            print(f"  {name:20s} {r['ours_mean']:>5.2f} {r['naive_mean']:>6.2f}  "
                  f"{r['ours_higher']:>14d} / {r['tie']:>3d} / {r['naive_higher']:<12d}  {pfmt(r['p_wilcoxon']):>9s}")
    cities = per_city(people)
    print("\nMatching accuracy by city (trials the city appeared in)")
    for c, v in sorted(cities.items(), key=lambda kv: kv[1]["accuracy"]):
        print(f"  {c:12s} {v['split']:9s} {v['accuracy']:>5.0%}  (n={v['trials']})")
    return dict(participants=len(people), matching=M, ratings=R, by_city=cities)


def figure(results):
    vs = list(results)
    fig, axes = plt.subplots(len(vs), 2, figsize=(10, 3.2 * len(vs)), squeeze=False)
    for row, v in zip(axes, vs):
        M, R = results[v]["matching"], results[v]["ratings"]
        names = [k for k, m in M.items() if m]
        acc = [M[k]["accuracy"] for k in names]
        err = np.array([[M[k]["accuracy"] - M[k]["ci95"][0], M[k]["ci95"][1] - M[k]["accuracy"]] for k in names]).T
        ax = row[0]
        ax.bar(names, acc, yerr=err, capsize=4, color="#1d3557")
        ax.axhline(0.5, color="#e4572e", ls="--", lw=1)
        ax.text(len(names) - 0.5, 0.51, "chance", color="#e4572e", ha="right", va="bottom", fontsize=8)
        for i, k in enumerate(names):
            ax.text(i, 0.04, f"n={M[k]['trials']}", ha="center", color="white", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("matching accuracy")
        ax.set_title(f"{v}: which melody goes with which photo? (95% CI)", fontsize=10)
        ax = row[1]
        names = [k for k, r in R.items() if r]
        x = np.arange(len(names))
        ax.bar(x - 0.2, [R[k]["ours_mean"] for k in names], 0.4, yerr=[R[k]["ours_se"] for k in names], capsize=3,
               color="#1d3557", label="ours")
        ax.bar(x + 0.2, [R[k]["naive_mean"] for k in names], 0.4, yerr=[R[k]["naive_se"] for k in names], capsize=3,
               color="#b8c2cf", label="naive pixel height")
        ax.set_xticks(x, names)
        ax.set_ylim(1, 5)
        ax.set_ylabel("sounds like music (1-5)")
        ax.set_title(f"{v}: musicality rating (± s.e.)", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(LT / "fig_listening.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    if not SRC.exists():
        sys.exit(f"no responses yet: put one participant's JSON line per line in {SRC}")
    people = load(SRC)
    if not people:
        sys.exit(f"no test results found in {SRC}")
    by_v = {}
    for r in people:
        by_v.setdefault(r.get("melody_version", "?"), []).append(r)
    results = {v: report(v, ps) for v, ps in sorted(by_v.items())}
    C.save_json(LT / "analysis.json", results)
    figure(results)
    print("\nwrote", LT / "analysis.json", "and", LT / "fig_listening.png")
