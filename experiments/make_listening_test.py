"""Build a pilot listening test (static page + audio) in outputs/listening/.

Part 1 - musicality: for a few cities, rate our melody and the naive pixel-height version (1-5), order hidden.
Part 2 - matching: two skyline photos, two melodies (ours); which melody goes with which photo? (chance 50%)

Every city with notes for the chosen version is in the pool (v4 / v3: the tuning photos plus data/heldout/ and
data/heldout2/; v2: tuning photos only). Each participant gets a random sample of P1_N cities and P2_N photo pairs, so
the test stays ~10 minutes; every answer records which set each city came from, so held-out matching can be scored
on its own.

Run after `experiments/melody_v4.py` (with --heldout and --heldout2 for those cities; or melody_v3.py / iter2.py layers):
    .venv/bin/python experiments/make_listening_test.py [v4|v3|v2]      (default v4)
Open outputs/listening/test.html in a browser (index.html is the viewer, see make_viewer.py); at the end the page shows the scores and a JSON line to
paste into the team's results sheet. Nothing is uploaded.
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
(LT / "audio").mkdir(parents=True, exist_ok=True)
(LT / "img").mkdir(parents=True, exist_ok=True)

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v4"
P1_N, P2_N = 6, 10  # questions per participant in part 1 / part 2
split_of = {c: sp for sp in ("tune", "heldout", "heldout2") for c in iter2.cities(sp)}
cities = [c for c in split_of if (iter2.IT / f"{c}_{VERSION}_notes.json").exists()]
if missing := sorted(set(split_of) - set(cities)):
    print("no", VERSION, "notes for (skipped):", ", ".join(missing))
for name in cities:
    masks, scores, depth, img = iter2.load_city(name)
    H, W = masks.shape[1:]
    d = json.load(open(iter2.IT / f"{name}_{VERSION}_notes.json"))
    notes = d["notes"]
    ours = C.render_notes(notes, W, d.get("meta", {}).get("step_s", C.STEP_S))  # v4 has a tempo per city
    kept = [dict(i=n["mask"], top=n["top"]) for n in notes if n.get("mask", -1) >= 0]  # buildings only (no bass/pad)
    naive = C.render_naive(C.naive_curve(kept, masks, H, W), len(ours) / C.SR)
    C.save_wav(LT / "audio" / f"{name}_ours.wav", ours)
    C.save_wav(LT / "audio" / f"{name}_naive.wav", naive)
    src = C.city_paths()[name]
    im = Image.open(src).convert("RGB")
    im.thumbnail((900, 900))
    im.save(LT / "img" / f"{name}.jpg", quality=88)
    print("prepared", name)

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Skyline melodies - listening test</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Lato:wght@400;700&display=swap" rel="stylesheet">
<style>
 :root{--ink:#1d1d1f;--mute:#6e6e73;--line:#d2d2d7;--acc:#2b59c3;--bg:#fbfbfd}
 *{box-sizing:border-box} body{margin:0;font:16px/1.5 Lato,system-ui,sans-serif;color:var(--ink);background:var(--bg)}
 main{max-width:860px;margin:0 auto;padding:40px 20px 80px}
 h1{font-size:28px;margin:0 0 6px} h2{font-size:20px;margin:0 0 4px} .mute{color:var(--mute)}
 .card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:22px;margin:22px 0}
 .row{display:flex;gap:18px;flex-wrap:wrap} .col{flex:1 1 300px}
 img{width:100%;border-radius:10px;display:block;aspect-ratio:2.2/1;object-fit:cover}
 audio{width:100%;margin:6px 0 10px}
 .lab{font-weight:600;font-size:15px}
 .choices{display:flex;gap:8px;flex-wrap:wrap;margin-top:6px}
 .choices label{border:1px solid var(--line);border-radius:999px;padding:6px 14px;cursor:pointer;user-select:none}
 .choices input{display:none} .choices input:checked+span{color:#fff}
 .choices label:has(input:checked){background:var(--acc);border-color:var(--acc);color:#fff}
 button{font:inherit;background:var(--acc);color:#fff;border:0;border-radius:10px;padding:10px 20px;cursor:pointer}
 button:disabled{opacity:.4;cursor:default}
 textarea{width:100%;height:110px;font-family:inherit;font-size:12px;line-height:1.4;border:1px solid var(--line);border-radius:8px;padding:8px}
 .big{font-size:40px;font-weight:700}
 .progress{height:4px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:14px}
 .progress div{height:100%;background:var(--acc);width:0}
</style></head><body><main>
<div id="app"></div>
</main>
<script>
const AUDIO = "wav"; // export_site.py switches this to "m4a" (compressed) for the hosted copy
const SPLIT = __SPLITS__, CITIES = Object.keys(SPLIT), P1_N = __P1_N__, P2_N = __P2_N__;
const shuffle = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
// trials, randomised once per participant
const part1 = shuffle(CITIES).slice(0, P1_N).map(c => ({ city: c, order: shuffle(["ours", "naive"]) }));
const pairs = []; for (let i = 0; i < CITIES.length; i++) for (let j = i + 1; j < CITIES.length; j++) pairs.push([CITIES[i], CITIES[j]]);
const part2 = shuffle(pairs).slice(0, P2_N).map(p => { const imgs = shuffle(p); return { photos: imgs, melodies: shuffle(p) }; });
const steps = [{ kind: "intro" }, ...part1.map((t, i) => ({ kind: "p1", t, i })), { kind: "mid" },
               ...part2.map((t, i) => ({ kind: "p2", t, i })), { kind: "done" }];
let s = 0; const answers = { p1: [], p2: [] };
const app = document.getElementById("app");
const bar = () => `<div class="progress"><div style="width:${100 * s / (steps.length - 1)}%"></div></div>`;
const radios = (name, opts) => `<div class="choices">${opts.map(([v, l]) => `<label><input type="radio" name="${name}" value="${v}"><span>${l}</span></label>`).join("")}</div>`;
function render() {
  const st = steps[s]; let h = "";
  if (st.kind === "intro") {
    h = `<h1>Can you hear a skyline?</h1><p class="mute">We turned photos of city skylines into short melodies: each building plays one note, taller buildings play higher notes, and the melody moves left to right across the photo.</p>
    <div class="card"><b>Part 1</b> (${part1.length} questions): rate how much each clip sounds like music.<br><b>Part 2</b> (${part2.length} questions): match two melodies to two photos.<br><span class="mute">About 10 minutes. Headphones help (left-right position is panned). You don't need to listen to every clip to the end.</span></div>
    <button onclick="next()">Start</button><p class="mute" style="font-size:13px;margin-top:28px"><a href="credits.html" target="_blank">Photo credits</a></p>`;
  } else if (st.kind === "p1") {
    const { t, i } = st;
    h = `<h2>Part 1 - question ${i + 1} of ${part1.length}</h2><p class="mute">How much does each clip sound like music? (1 = noise, 5 = clearly music)</p>
    <div class="card">${t.order.map((k, j) => `<div class="lab">Clip ${"XY"[j]}</div><audio controls preload="none" src="audio/${t.city}_${k}.${AUDIO}"></audio>${radios("r" + j, [1, 2, 3, 4, 5].map(v => [v, v]))}<br>`).join("")}</div>
    <button id="go" disabled onclick="saveP1()">Next</button>${bar()}`;
  } else if (st.kind === "mid") {
    h = `<h2>Part 2 - matching</h2><p class="mute">You'll see two skyline photos and hear two melodies. Pick which melody belongs to photo A (the other one goes with photo B). Guess if you're unsure.</p><button onclick="next()">Continue</button>${bar()}`;
  } else if (st.kind === "p2") {
    const { t, i } = st;
    h = `<h2>Part 2 - question ${i + 1} of ${part2.length}</h2>
    <div class="row">${t.photos.map((c, j) => `<div class="col"><div class="lab">Photo ${"AB"[j]}</div><img src="img/${c}.jpg" alt="skyline photo ${"AB"[j]}"></div>`).join("")}</div>
    <div class="card">${t.melodies.map((c, j) => `<div class="lab">Melody ${j + 1}</div><audio controls preload="none" src="audio/${c}_ours.${AUDIO}"></audio>`).join("")}
    <div class="lab" style="margin-top:6px">Which melody goes with photo A?</div>${radios("m", [[0, "Melody 1"], [1, "Melody 2"]])}</div>
    <button id="go" disabled onclick="saveP2()">Next</button>${bar()}`;
  } else {
    const correct = answers.p2.filter(a => a.correct).length;
    const mean = k => { const v = answers.p1.map(a => a[k]); return (v.reduce((x, y) => x + y, 0) / v.length).toFixed(2); };
    const blob = JSON.stringify({ when: new Date().toISOString(), melody_version: "__VERSION__", ...answers });
    h = `<h1>Thank you!</h1><div class="row"><div class="card col"><div class="mute">Matching</div><div class="big">${correct} / ${answers.p2.length}</div><div class="mute">chance would be about ${answers.p2.length / 2}</div></div>
    <div class="card col"><div class="mute">Average "sounds like music" rating</div><div class="big">${mean("ours")} vs ${mean("naive")}</div><div class="mute">one note per building vs. pixel-height pitch</div></div></div>
    <div class="card"><div class="lab">Results for the team</div><p class="mute">Copy this and send it to whoever asked you to take the test.</p><textarea readonly onclick="this.select()">${blob}</textarea></div>`;
  }
  app.innerHTML = h;
  app.querySelectorAll("input[type=radio]").forEach(r => r.addEventListener("change", () => {
    const go = document.getElementById("go"); if (!go) return;
    const groups = new Set([...app.querySelectorAll("input[type=radio]")].map(x => x.name));
    go.disabled = ![...groups].every(g => app.querySelector(`input[name="${g}"]:checked`));
  }));
  // only one clip plays at a time
  app.querySelectorAll("audio").forEach(a => a.addEventListener("play", () => app.querySelectorAll("audio").forEach(b => b !== a && b.pause())));
  window.scrollTo(0, 0);
}
function val(name) { return +app.querySelector(`input[name="${name}"]:checked`).value; }
function next() { s++; render(); }
function saveP1() { const { t } = steps[s]; const r = [val("r0"), val("r1")]; answers.p1.push({ city: t.city, split: SPLIT[t.city], order: t.order, [t.order[0]]: r[0], [t.order[1]]: r[1] }); next(); }
function saveP2() { const { t } = steps[s]; const pick = val("m"); answers.p2.push({ photos: t.photos, splits: t.photos.map(c => SPLIT[c]), melodies: t.melodies, picked_for_A: t.melodies[pick], correct: t.melodies[pick] === t.photos[0] }); next(); }
render();
</script></body></html>
"""
(LT / "test.html").write_text(HTML.replace("__SPLITS__", json.dumps({c: split_of[c] for c in cities}))
                              .replace("__P1_N__", str(P1_N)).replace("__P2_N__", str(P2_N)).replace("__VERSION__", VERSION))
print("wrote", LT / "test.html", "| melody version:", VERSION, "|", len(cities), "cities")
