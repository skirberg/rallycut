# rallycut

**Point a phone at the court, hit, drop the video in. Out comes the reel.**

<p align="center"><img src="docs/demo.gif" width="560" alt="Left: the raw phone angle, the player small in a frame of sky and dirt. Right: rallycut's follow-cam, leveled and graded, tracking the same forehand."></p>

rallycut turns a raw tennis session into highlights with no editing. It finds the rallies, follows you with a virtual camera, levels the frame, grades night footage, and replays your best swing in slow motion.

```bash
python rallycut.py session.mov
```

## What you get

Everything goes in a `session highlights/` folder next to the video:

| File | What it is |
|---|---|
| `session highlights vertical.mp4` | A 9:16 follow-cam reel for Instagram, TikTok or Stories, with a 0.5x replay after every rally |
| `session highlights court.mp4` | A 16:9 full-court reel: the court band only, without the sky or ground |
| `rallies/` | Every rally as its own clip |
| `rallies.json` | Every strike, swing and rally with its score, so the cut can be re-tuned without re-running detection |

## How it decides

Most auto-cutters listen for ball strikes and stop there. That breaks the moment someone is hitting on the next court. rallycut makes sound and sight agree:

1. **It listens.** A 1.2–6 kHz band-pass isolates the racquet crack. Each sound is scored against the recording's own noise floor.
2. **It watches.** YOLO11 pose tracks the near player and measures wrist speed relative to body height. A spike in wrist speed is a swing.
3. **It cross-checks.** A shot only counts when a swing and a strike sound land within 0.35 s of each other. On the first real session, 88% of detected swings matched a strike.
4. **It builds rallies.** Matched shots chain into a rally while they keep tennis rhythm. Rallies are ranked by shots, length, swing speed and how much you move.
5. **It films.** A virtual camera crops about 1.8x into the 4K frame and follows you along a dead-zoned, zero-phase-smoothed path, so it moves like an operator and doesn't jitter. It also corrects horizon tilt from the net and fence lines.
6. **It finishes.** It adds a night grade (denoise, lift, contrast, lamps tamed), loudness-normalised court sound, and a 0.5x replay framed around the whole swing, from prep to follow-through.

The same audio-plus-vision idea appears in research (Huang et al., *Detection of Ball Hits in a Tennis Game Using Audio and Visual Information*, APSIPA 2012) and in open tools like TennisHighlights and RallyClip. rallycut adds the swing-to-strike match, the follow-cam and the replays.

## Setup

```bash
brew install ffmpeg
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python rallycut.py ~/Movies/session.mov
```

- **Model:** the YOLO11 pose weights download on the first run.
- **Speed:** pose runs on the Apple GPU (`mps`) at 15 fps on a 1280 px stream, about 10 minutes for a 5-minute 4K clip on an M-series laptop. It checkpoints every 40 s of video, so a crash resumes where it stopped.

## Film it so it cuts itself

- **Height:** put the phone a metre or so up on the fence behind the baseline. On the ground, most of the frame is sky and dirt (rallycut crops that away, but height is better).
- **Sound:** keep it on. Half the detection is listening.
- **Format:** shoot 4K/60. The follow-cam crops in, and 4K keeps the crop sharp.

## Tuning

- `--top N`: how many rallies go in the reel (default 8).
- `rallies()` in `rallycut.py`: the 0.35 s swing-to-strike window and the 4.5 s rally gap.
- `swings()`: the wrist-speed threshold (2.5 body-heights/s).
- `GRADE`: the ffmpeg look.

## License

AGPL-3.0, because pose detection runs on [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. Use it, change it and share it, but a modified version you run as a service has to publish its source too.
