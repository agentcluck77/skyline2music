# skyline2music

UC Berkeley CS180 final project: turn a city skyline photo into a melody (each building plays one note: taller = higher, wider = longer, depth = instrument layer), and turn a melody back into a skyline image with ControlNet.

## Layout

| Path | What |
|---|---|
| `notebooks/01_segmentation_depth.ipynb` | SAM3 ("building") instance masks + Depth Anything V2 depth |
| `notebooks/02_music_mapping.ipynb` | buildings -> notes, synth, MIDI, naive pixel-height baseline |
| `notebooks/03_controlnet.ipynb` | melody -> silhouette -> SD1.5 + Canny ControlNet skyline |
| `s2m/core.py` | the same pipeline as importable functions, plus iteration-2 changes |
| `experiments/iter2.py` | iteration-2 experiments (nested-mask cleanup, adaptive depth layers, ControlNet round-trip score) |
| `experiments/melody_v3.py` | v3 melody mapping vs v2: audio, piano rolls, stats |
| `experiments/melody_v4.py` | v4 (v3 arranged as music) vs v3: audio, piano rolls, skyline-match test, ablation, round trip |
| `experiments/melody2skyline.py` | feasibility study of the reverse direction on melodies that did not come from a skyline (public-domain tunes, stress tests): melody -> silhouette -> ControlNet -> read back with SAM3; encodings, decoders, mode via sky colour |
| `experiments/audio2skyline.py` | your own recording (mp4/m4a/mp3/wav, one melody line) -> notes (YIN pitch tracking) -> skyline -> notes read back, in `outputs/m2s/audio/<name>/` |
| `experiments/wave2skyline.py` | waveform -> skyline without notes (TA suggestion): building edges from onsets, heights from loudness, setbacks from how long the sound stays loud, frequency bands as depth rows; works on chords, drums, full mixes, speech. Stage 1: silhouettes + Canny only, side by side with the note route, in `outputs/w2s/` |
| `experiments/make_viewer.py` (+ `viewer.html`) | the results page `outputs/listening/index.html`: every city's photo and piano rolls, with a playhead that follows the audio |
| `experiments/make_m2s_section.py` | the results page's "Melody -> skyline" section (demo mp4 + every tune: silhouette, generated skyline, read-back, audio); `make_viewer.py` runs it |
| `experiments/make_listening_test.py` | builds the listening test page `outputs/listening/test.html` |
| `experiments/export_site.py` | copies both pages into `outputs/site/` with compressed audio (~28 MB instead of ~270 MB) + a photo credits page, for hosting |
| `docs/` | the final report page (`docs/index.html`), with the results viewer in `docs/viewer/` (a copy of `outputs/site/`) |
| `experiments/make_vision_figs.py` | pictures for the report's vision pipeline section, in `docs/assets/vision/` |
| `experiments/make_learned.py` | images, audio and data for the report's "What we learned" section, in `docs/assets/learned/` |
| `experiments/analyze_listening.py` | scores the collected test responses (matching accuracy + significance, musicality ratings) |

`data/` and `outputs/` are gitignored: every machine needs its own copy of the photos, and outputs are regenerated.

## Data

Put the skyline photos in `data/`, named by city (the file stem is the city name everywhere):
`chicago.jpg`, `toronto.jpg`, `singapore.png`, `taipei.png`. Every melody setting was tuned on these four.
(`toronto.jpg` was called `seattle.jpg` until a reverse image search showed it is a Toronto panorama; the photo and
every result are unchanged. Sources: `data/CREDITS.md`.)

`data/heldout/` holds 9 more skylines from Wikimedia Commons (Auckland, Buenos Aires, Doha, Frankfurt,
Hong Kong, Kuala Lumpur, Melbourne, Shanghai, Sydney; sources and licenses in `data/heldout/CREDITS.md`). They are a
test set: nothing is tuned on them. Experiments use the four tuning photos by default; pass `--heldout` to
`melody_v4.py` to run the frozen settings on the held-out set (`iter2.py extract` processes every folder).

`data/heldout2/` holds 5 more (Bangkok, Brisbane, Panama City, Rotterdam, Shenzhen), added after v4's
mode rule and landmark hold were revised using the first held-out set, so they are the clean test of those fixes.
Use `--heldout2`.

## Setup

**Mac (Apple Silicon) or any machine without Docker:**

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision "transformers>=5.8" "huggingface_hub>=1.5,<2" diffusers accelerate \
    pretty_midi opencv-python-headless matplotlib scipy pillow
.venv/bin/hf auth login     # SAM3 is gated: request access at https://huggingface.co/facebook/sam3 first
```

**NVIDIA GPU with Docker:** `docker compose up`, then open the notebooks at http://127.0.0.1:8888 (set `HF_TOKEN` in `.env`).

Models downloaded on first run: SAM3 (~3.4 GB), Depth Anything V2 Large (~1.3 GB), SD1.5 fp16 + Canny ControlNet (~3.5 GB).

## Run

```bash
.venv/bin/python experiments/iter2.py extract     # depth (3 views) + SAM3 masks          ~2 min on M4 Pro
.venv/bin/python experiments/iter2.py layers      # before/after figures, wav, midi, notes  seconds
.venv/bin/python experiments/iter2.py roundtrip   # 30 ControlNet images + SAM3 + scores
.venv/bin/python experiments/melody_v3.py         # v3 melodies (lead follows the outline) vs v2
.venv/bin/python experiments/melody_v4.py         # v4 melodies (phrases, chords, beat, mode/tempo per photo) vs v3
.venv/bin/python experiments/melody_v4.py roundtrip   # v3 vs v4 lead lines through ControlNet + SAM3
.venv/bin/python experiments/melody_v4.py --heldout             # same metrics on the 9 held-out cities
.venv/bin/python experiments/melody_v4.py roundtrip --heldout   # held-out round trip (36 images, ~18 min)
.venv/bin/python experiments/melody_v4.py --heldout2            # same on the 5 fresh cities
.venv/bin/python experiments/melody_v4.py roundtrip --heldout2  # fresh round trip (20 images, ~10 min)
.venv/bin/python experiments/melody2skyline.py       # reverse direction on real tunes (~112 images, ~50 min) -> outputs/m2s/
.venv/bin/python experiments/audio2skyline.py clip.mp4 --start 0 --dur 15   # your own recording -> skyline (~1 min)
.venv/bin/python experiments/wave2skyline.py demo    # waveform route on 8 synthesised clips: silhouettes vs note route (seconds)
.venv/bin/python experiments/wave2skyline.py clip.m4a --start 0 --dur 15   # same on your own audio (any kind, not just one melody)
.venv/bin/python experiments/make_viewer.py           # results page with synced playhead
.venv/bin/python experiments/make_listening_test.py   # v4 by default; add "v3" or "v2" to test another mapping
.venv/bin/python experiments/export_site.py           # hostable copy in outputs/site/ (see below)
.venv/bin/python experiments/analyze_listening.py     # score data/listening/responses.jsonl (see below)
```

Melody versions: **v1** = notebook 02; **v2** = v1 + nested-mask cleanup + adaptive depth layers; **v3** = v2 with the lead line tracing the skyline outline, held landmarks, and pitch measured against the city's typical rooftop instead of stretched to C3–C6; **v4** = v3 arranged as music: phrases that end on a held chord tone at sky gaps and valleys, one chord per bar (bass + pad) chosen to fit the melody, note lengths snapped to a 4/4 beat with stepping notes across big leaps, and a mode (sky colour: grey / overcast = aeolian ... vivid blue = lydian) and tempo (how jagged the outline is) per photo. After the held-out test, v4 was revised: the mode used to come from overall photo brightness, which barely varies between daytime photos, and landmarks are now held one extra beat instead of up to two.

Outputs land in `outputs/iter2/` (figures, `*_v1.wav` = notebook-02 pipeline, `*_v2.wav` = iteration 2, `*_notes.json`, `roundtrip_results.json`; held-out runs write `melody_v4_stats_heldout.json`, `roundtrip_v34_heldout.json`, etc.) and `outputs/listening/`.

## Results page and listening test

`outputs/listening/` is self-contained (pages + audio + photos, ~270 MB, mostly WAV audio). Both pages cover all 18
cities, so run `melody_v4.py --heldout` and `--heldout2` before building them. Serve it (it must be over http, not `file://`):

```bash
python3 -m http.server 8777 --directory outputs/listening
```

- http://127.0.0.1:8777 is the results page: the interactive version of `fig_melody_v3.png`. Play v4, v3, v2 or the naive baseline for any city; the segment of the skyline that is sounding lights up on the photo and on the piano roll. Click a roll or the photo to jump there. Each city is labelled tuning photo / held-out / fresh test, with a jump bar at the top.
- http://127.0.0.1:8777/test.html is the listening test for participants (v4). Each participant rates 6 random cities (ours vs naive) and matches 10 random photo pairs drawn from all 18 cities. The last screen shows their scores and a JSON line to collect in the team's results sheet; every answer records which set each city came from, so held-out matching can be scored on its own.

### Putting it online

**Just want to see the site?** The built copy `outputs/site/` is committed (the rest of `outputs/` and `data/` are not), so
no `.venv`, models or photos are needed. From the repo root:

```bash
python3 -m http.server 8778 --directory outputs/site    # then open http://localhost:8778 (test: /test.html)
```

To rebuild it after changing the pipeline or the pages, follow the steps below and commit the new `outputs/site/`.

`outputs/listening/` is for local use (WAV audio, ~270 MB). For a public link, build the small copy:

```bash
.venv/bin/python experiments/export_site.py      # -> outputs/site/ (~28 MB): AAC audio, gzipped label maps, credits.html
```

It needs macOS's built-in `afconvert` (or `ffmpeg` elsewhere). `outputs/site/` is plain static files, so any static host
works, e.g. drag the folder onto Netlify Drop (app.netlify.com/drop), or push its contents to a GitHub Pages repo.
Check it locally first with `python3 -m http.server 8778 --directory outputs/site`.

The Wikimedia photos are CC BY / BY-SA, so the public pages must credit them: `credits.html` is built from every
`CREDITS.md` under `data/` and linked from both pages. The 4 tuning photos have no credits file yet; add
`data/CREDITS.md` with the same table (File | Source | Author | License) before publishing. The export warns until you do.
Participants' answers never leave their browser; they copy their JSON line and send it to you.

### Collecting and scoring responses

1. Each participant ends the test with a JSON line ("Results for the team"). Paste every line into
   `data/listening/responses.jsonl`, one per line (extra text around a line, blank lines and `#` comments are fine;
   duplicates are dropped).
2. Run `.venv/bin/python experiments/analyze_listening.py`. It prints, per melody version (v3 pilot and v4 are never pooled):
   - **matching**: correct / trials vs 50% chance (exact binomial test, 95% interval), how many participants beat 50%
     (sign test; the safer number, since one person's trials are not independent), the same for held-out-only pairs,
     and accuracy per city;
   - **musicality**: mean 1-5 rating of ours vs the naive pixel-height sweep, Wilcoxon test on each participant's mean difference.
3. It writes `outputs/listening/analysis.json` and `fig_listening.png` (bars with 95% intervals, chance line).

About 15-20 participants (150-200 matching trials) is enough to separate a real effect from chance and to say something
about the held-out cities on their own.
