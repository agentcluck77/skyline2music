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
| `experiments/make_viewer.py` (+ `viewer.html`) | the results page `outputs/listening/index.html`: every city's photo and piano rolls, with a playhead that follows the audio |
| `experiments/make_listening_test.py` | builds the pilot listening test page `outputs/listening/test.html` |

`data/` and `outputs/` are gitignored: every machine needs its own copy of the photos, and outputs are regenerated.

## Data

Put the skyline photos in `data/`, named by city (the file stem is the city name everywhere):
`chicago.jpg`, `seattle.jpg`, `singapore.png`, `taipei.png`.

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
.venv/bin/python experiments/make_viewer.py           # results page with synced playhead
.venv/bin/python experiments/make_listening_test.py   # add "v4" or "v2" to test another mapping
```

Melody versions: **v1** = notebook 02; **v2** = v1 + nested-mask cleanup + adaptive depth layers; **v3** = v2 with the lead line tracing the skyline outline, held landmarks, and pitch measured against the city's typical rooftop instead of stretched to C3–C6; **v4** = v3 arranged as music: phrases that end on a held chord tone at sky gaps and valleys, one chord per bar (bass + pad) chosen to fit the melody, note lengths snapped to a 4/4 beat with stepping notes across big leaps, and a mode (photo brightness, darkest = phrygian ... brightest = lydian) and tempo (how jagged the outline is) per photo.

Outputs land in `outputs/iter2/` (figures, `*_v1.wav` = notebook-02 pipeline, `*_v2.wav` = iteration 2, `*_notes.json`, `roundtrip_results.json`) and `outputs/listening/`.

## Results page and listening test

`outputs/listening/` is self-contained (pages + audio + photos). Serve it (it must be over http, not `file://`):

```bash
python3 -m http.server 8777 --directory outputs/listening
```

- http://127.0.0.1:8777 is the results page: the interactive version of `fig_melody_v3.png`. Play v4, v3, v2 or the naive baseline for any city; the segment of the skyline that is sounding lights up on the photo and on the piano roll. Click a roll or the photo to jump there.
- http://127.0.0.1:8777/test.html is the listening test for participants. Each participant gets a random order. The last screen shows their scores and a JSON line to collect in the team's results sheet.
