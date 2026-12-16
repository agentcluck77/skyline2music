"""Copy the results page + listening test into a small folder you can put on any static host.

outputs/listening/ uses WAV audio (~270 MB for 18 cities); this writes outputs/site/ with the same pages, AAC audio
(.m4a, ~14x smaller, plays in every current browser), gzipped label maps and a photo credits page (credits.html, built from every
CREDITS.md under data/; the CC BY / BY-SA photos need visible credit once the pages are public).

Run after make_viewer.py and make_listening_test.py:
    .venv/bin/python experiments/export_site.py
Needs an AAC encoder: macOS's built-in afconvert, or ffmpeg anywhere else. Clips that are already converted and
unchanged are skipped, so re-running is quick.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gzip
import html
import re
import shutil
import subprocess

from s2m import core as C

SRC, DST = C.OUT / "listening", C.OUT / "site"
EXT, KBPS = "m4a", 96


def encoder():
    if shutil.which("afconvert"):
        return lambda a, b: ["afconvert", "-f", "m4af", "-d", "aac", "-b", str(KBPS * 1000), str(a), str(b)]
    if shutil.which("ffmpeg"):
        return lambda a, b: ["ffmpeg", "-loglevel", "error", "-y", "-i", str(a), "-c:a", "aac", "-b:a", f"{KBPS}k", str(b)]
    sys.exit("no AAC encoder found: needs macOS afconvert or ffmpeg")


def audio():
    enc, out = encoder(), DST / "audio"
    out.mkdir(parents=True, exist_ok=True)
    wavs = sorted((SRC / "audio").glob("*.wav"))
    keep = set()
    for k, w in enumerate(wavs, 1):
        m = out / (w.stem + "." + EXT)
        keep.add(m.name)
        if not m.exists() or m.stat().st_mtime < w.stat().st_mtime:
            subprocess.run(enc(w, m), check=True)
        print(f"\r  audio {k}/{len(wavs)}", end="", flush=True)
    print()
    for m in out.iterdir():  # clips whose WAV is gone
        if m.name not in keep:
            m.unlink()


def credits():
    """Rows of every markdown table under data/**/CREDITS.md: file | source | author | license."""
    rows, have = [], set()
    for f in sorted(C.DATA.rglob("CREDITS.md")):
        for line in f.read_text().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 4 and re.search(r"\.(jpe?g|png)$", cells[0], re.I):
                rows.append(cells)
                have.add(Path(cells[0]).stem)
    missing = sorted(set(C.city_paths()) - have)
    link = lambda s: re.sub(r"\[([^\]]+)\]\(((?:[^()\s]|\([^()\s]*\))+)\)",  # URLs may contain (...)
                            lambda m: f'<a href="{html.escape(m.group(2))}">{html.escape(m.group(1))}</a>', s)
    trs = "\n".join(f"<tr><td>{html.escape(C.city_name(Path(f).stem))}</td><td>{link(s)}</td><td>{link(a)}</td><td>{link(l)}</td></tr>"
                    for f, s, a, l in rows)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>skyline2music - photo credits</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Lato:wght@400;700&display=swap" rel="stylesheet">
<style>body{{margin:0;font:15px/1.5 Lato,system-ui,sans-serif;color:#1d1d1f;background:#f6f6f8}}
main{{max-width:1000px;margin:0 auto;padding:36px 20px 60px}} a{{color:#1d3557}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:14px}} td,th{{border:1px solid #e3e3e8;padding:6px 10px;text-align:left;vertical-align:top}}</style>
</head><body><main><h1>Photo credits</h1>
<p>Skyline photos from Wikimedia Commons and other sources. The licence is listed for each photo; Singapore and Taipei are not openly licensed. Changes made: resized, converted
to JPEG, metadata removed; shown with segmentation overlays on the results page. <a href="index.html">Back to the results</a></p>
<table><tr><th>City</th><th>Source</th><th>Author</th><th>Licence</th></tr>
{trs}
</table></main></body></html>
"""
    for d in (DST, SRC):  # the local copy links to it too
        (d / "credits.html").write_text(page)
    return missing


def main():
    if not (SRC / "index.html").exists() or not (SRC / "test.html").exists():
        sys.exit("build the pages first: make_viewer.py and make_listening_test.py")
    DST.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(DST / "img", ignore_errors=True)  # small: copy fresh every time
    shutil.copytree(SRC / "img", DST / "img")
    shutil.rmtree(DST / "viewer", ignore_errors=True)
    (DST / "viewer").mkdir()
    for f in (SRC / "viewer").iterdir():  # label maps gzipped (the page checks the magic bytes and decompresses)
        if f.suffix == ".bin":
            (DST / "viewer" / (f.name + ".gz")).write_bytes(gzip.compress(f.read_bytes(), 9, mtime=0))
        else:
            shutil.copy2(f, DST / "viewer" / f.name)
    switch = {"index.html": [('const AUDIO = "wav";', f'const AUDIO = "{EXT}";'), ('const LABELS = "bin";', 'const LABELS = "bin.gz";')],
              "test.html": [('const AUDIO = "wav";', f'const AUDIO = "{EXT}";')]}
    for page, subs in switch.items():
        s = (SRC / page).read_text()
        for a, b in subs:
            assert s.count(a) == 1, f"{page}: setting {a!r} not found (rebuild the page)"
            s = s.replace(a, b)
        (DST / page).write_text(s)
    audio()
    missing = credits()
    size = sum(f.stat().st_size for f in DST.rglob("*") if f.is_file())
    print(f"wrote {DST} ({size / 1e6:.0f} MB)")
    if missing:
        print("WARNING: no credit recorded for", ", ".join(missing),
              "- add their source / author / licence to a CREDITS.md in data/ (same table format) before publishing")


if __name__ == "__main__":
    main()
