# rallycut: agent notes

Tennis video in, highlight reel out. Python 3.12, ffmpeg, Ultralytics YOLO11 pose on Apple `mps`.

## Commands
- Setup: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt` (plus `brew install ffmpeg`).
- Run: `.venv/bin/python rallycut.py <video> [-o out] [--top 8]`.
- Pose only: `.venv/bin/python pose.py <video> <out.json>`. Checkpoints to `<out>.part` every 600 frames and resumes.

## How it's built
- `rallycut.py`: audio strikes, then player track, then swings, then rallies (swing must land within 0.35 s of a strike), then the camera path, then ffmpeg renders. Uses `sendcmd` for per-frame crop x.
- Detection is cached in `<out>/.work/` (pose.json, audio.wav). Delete rendered clips there to re-render without re-detecting.

## Gotchas
- Run one heavy job at a time on 8 GB Macs. 4K decode plus pose plus anything else crashed the machine on Dec 2 2026.
- Strike counts include sound from neighbouring courts. Use `his_shots` (vision-verified), not raw `shots`, for anything shown to a person.
- Before calling a render done, pull frames with `ffmpeg ... tile=` and look at them: edge strips from the level rotation and replay framing were both caught that way.
- Ultralytics is AGPL-3.0, so rallycut is AGPL-3.0 too. Keep the LICENSE as is.
