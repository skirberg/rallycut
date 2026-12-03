"""rallycut: raw tennis video in, highlight reel out.

  python rallycut.py <video> [-o out_dir] [--top 8]

How it decides (same idea the better open tools use, cross-checked so the next court can't fool it):
  1. Audio: band-pass 1.2-6 kHz (the racquet "crack"), loudness contrast against a 2 s running noise floor -> strike candidates.
  2. Vision: YOLO11 pose at 15 fps (pose.py). Pick out the near player by size + continuity, then his
     wrist speed (normalised by his height) -> his swings.
  3. Rallies: strikes within 3.2 s of each other, kept only if the player actually swings in them. Score = shots,
     length, how hard he swings, how much he moves.
  4. Camera: the phone sat on the ground, so most of the 4K frame is sky and dirt. A virtual camera crops in
     ~1.8x, follows him with a smoothed, dead-zoned path (no jitter), and levels the horizon.
  5. Look: night grade (denoise, lift, contrast, tame the lamps), loudness-normalised court sound, and a 0.5x
     replay of his hardest swing after each rally.
Outputs: a vertical follow-cam reel (9:16, for phone/IG), a full-court reel (16:9), each rally on its own, rallies.json.
"""
import argparse, json, math, subprocess, sys, os
from pathlib import Path
import numpy as np, scipy.io.wavfile as wavfile, scipy.signal as sg

HERE = Path(__file__).parent


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def probe(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate:stream_side_data=rotation:format=duration", "-of", "json", str(path)])
    j = json.loads(out); s = j["streams"][0]
    rot = abs(int(next((d.get("rotation", 0) for d in s.get("side_data_list", [])), 0)))
    W, H = (s["height"], s["width"]) if rot in (90, 270) else (s["width"], s["height"])
    n, d = map(int, s["r_frame_rate"].split("/"))
    return W, H, n / d, float(j["format"]["duration"])


# ---------- 1. audio ----------
def strikes(video, work):
    wav = work / "audio.wav"
    if not wav.exists():
        sh(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "24000", str(wav)])
    sr, a = wavfile.read(wav); a = a.astype(np.float32) / 32768
    b, aa = sg.butter(4, [1200, 6000], btype="band", fs=sr); x = sg.filtfilt(b, aa, a)
    hop = int(sr * 0.005)
    env = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, "same"))[::hop]
    db = 20 * np.log10(env + 1e-7); c = db - sg.medfilt(db, 401)
    pk, _ = sg.find_peaks(c, height=12, distance=int(0.3 / 0.005), prominence=10)
    return pk * 0.005, c[pk]


# ---------- 2. vision ----------
def track_player(pose):
    """Follow the near player: biggest person, constrained to move continuously."""
    fr = pose["frames"]; n = len(fr)
    box = np.full((n, 4), np.nan); kp = np.full((n, 17, 3), np.nan)
    prev = None
    for i, f in enumerate(fr):
        best, bs = None, -1
        for d in f["dets"]:
            b = np.array(d["box"]); h = b[3] - b[1]
            if h < 0.03: continue
            score = h * d["conf"]
            if prev is not None:
                dist = np.hypot((b[0] + b[2]) / 2 - (prev[0] + prev[2]) / 2, b[3] - prev[3])
                score *= math.exp(-dist / 0.08)
                if h < 0.45 * (prev[3] - prev[1]): score *= 0.2
            if score > bs: best, bs = d, score
        if best is not None:
            box[i] = best["box"]; kp[i] = best["kp"]; prev = box[i]
    # fill short gaps
    t = np.arange(n)
    for j in range(4):
        ok = ~np.isnan(box[:, j])
        if ok.sum() > 2: box[:, j] = np.interp(t, t[ok], box[ok, j])
    return box, kp


def swings(pose, box, kp):
    fps = pose["fps"]; h = box[:, 3] - box[:, 1]
    wr = kp[:, [9, 10], :2]                                     # wrists
    conf = np.nan_to_num(kp[:, [9, 10], 2])
    v = np.linalg.norm(np.diff(wr, axis=0), axis=-1) * fps / h[1:, None]   # body-heights per second
    v[(conf[1:] < 0.3)] = 0
    v = np.nan_to_num(v).max(1)
    v = np.r_[0, sg.medfilt(v, 3)]
    pk, pr = sg.find_peaks(v, height=2.5, distance=int(0.5 * fps))  # tuned Dec 2: 88% of these land on a strike sound
    move = np.r_[0, np.abs(np.diff(sg.medfilt(np.nan_to_num((box[:, 0] + box[:, 2]) / 2), 5))) * fps]
    return pk / fps, v[pk], v, move


# ---------- 3. rallies ----------
def rallies(t_hit, c_hit, t_sw, s_sw, move, fps, gap=4.5):
    """A rally is built from HIS swings that coincide with a strike sound (vision and audio agree), chained while
    the gap between his shots stays under 4.5 s (the other side's shot sits in between). Audio-only chains are
    useless here: the next court never stops, so they merge into 100-second blobs."""
    mine = [(t, s) for t, s in zip(t_sw, s_sw) if len(t_hit) and np.min(np.abs(t_hit - t)) < 0.35]
    groups, cur = [], []
    for m in mine:
        if cur and m[0] - cur[-1][0] > gap: groups.append(cur); cur = []
        cur.append(m)
    if cur: groups.append(cur)
    out = []
    for g in groups:
        if len(g) < 2: continue
        a, b = g[0][0] - 1.5, g[-1][0] + 0.4          # incoming ball before his first shot
        shots = int(((t_hit >= a) & (t_hit <= b + 1.8)).sum())
        mv = float(move[int(a * fps):int(b * fps) + 1].mean())
        best = max(g, key=lambda m: m[1])
        score = len(g) * 2.0 + shots * 0.5 + best[1] * 0.3 + mv * 2.0
        out.append({"start": round(max(a, 0), 2), "end": round(b, 2), "shots": shots, "his_shots": len(g),
                    "best_swing_t": round(best[0], 2), "swing_speed": round(best[1], 1),
                    "movement": round(mv, 3), "score": round(score, 2)})
    return out


# ---------- 4. camera ----------
def camera_path(box, fps_pose, t0, t1, fps_out, crop_w_frac, W, H, aspect=9 / 16):
    """Smoothed crop-centre path (pixels) for [t0, t1]. Dead zone + zero-phase smoothing = calm operator."""
    n = int(round((t1 - t0) * fps_out))
    ts = t0 + np.arange(n) / fps_out
    idx = np.clip(ts * fps_pose, 0, len(box) - 1)
    cx = np.interp(idx, np.arange(len(box)), (box[:, 0] + box[:, 2]) / 2) * W
    # dead zone: ignore wiggles smaller than 6% of the crop
    cw = crop_w_frac * W; dz = 0.06 * cw
    held = np.empty_like(cx); held[0] = cx[0]
    for i in range(1, n):
        d = cx[i] - held[i - 1]
        held[i] = held[i - 1] + (d - math.copysign(dz, d) if abs(d) > dz else 0)
    win = max(5, int(fps_out * 1.2) | 1)
    sm = sg.savgol_filter(held, min(win, (n // 2) * 2 - 1 if n > 5 else 5), 2) if n > 7 else held
    return np.clip(sm, cw / 2, W - cw / 2)


def horizon_tilt(video, W, H, work):
    """Median angle of long near-horizontal lines (net, fence, baseline) over a few frames."""
    import cv2
    angs = []
    dur = probe(video)[3]
    for k, t in enumerate(np.linspace(5, dur - 5, 6)):
        p = work / f"h{k}.jpg"
        sh(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(video), "-frames:v", "1", "-vf", "scale=1080:-2", str(p)])
        g = cv2.imread(str(p), 0); e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 40, 120)
        L = cv2.HoughLinesP(e, 1, np.pi / 720, 80, minLineLength=int(0.3 * g.shape[1]), maxLineGap=10)
        if L is None: continue
        for x1, y1, x2, y2 in L.reshape(-1, 4):
            a = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if abs(a) < 5: angs.append(a)
    return float(np.median(angs)) if len(angs) >= 4 else 0.0


GRADE = ("hqdn3d=3:2:4:4,"
         "curves=master='0/0.02 0.25/0.30 0.5/0.56 0.8/0.84 1/0.96',"
         "eq=contrast=1.06:saturation=1.12:gamma=1.04,"
         "unsharp=5:5:0.35:5:5:0")


def render_rally(video, r, box, pose, W, H, fps, tilt, out_v, out_h, work, pre=1.2, post=1.6):
    t0 = max(0, r["start"] - pre); t1 = r["end"] + post
    # vertical follow-cam: crop height from his size, clamp 45%..80% of frame
    hfrac = np.nanmedian((box[:, 3] - box[:, 1])[int(t0 * pose["fps"]):int(t1 * pose["fps"]) + 1])
    ch = int(np.clip(hfrac * H * 3.3, 0.38 * H, 0.75 * H)) // 2 * 2  # he fills ~30% of the height
    cw = int(ch * 9 / 16) // 2 * 2
    cx = camera_path(box, pose["fps"], t0, t1, fps, cw / W, W, H)
    # vertical framing: his feet ~72% down the crop
    feet = np.nanmedian(box[int(t0 * pose["fps"]):int(t1 * pose["fps"]) + 1, 3]) * H
    y = int(np.clip(feet - 0.72 * ch, 0, H - ch)) // 2 * 2
    # keep the window off the empty wedges the level-rotation leaves at the frame edges
    m = abs(math.tan(math.radians(tilt))) * max(abs(y - H / 2), abs(y + ch - H / 2)) + 12
    cx = np.clip(cx, cw / 2 + m, W - cw / 2 - m)
    cmd_file = work / f"cam_{r['start']:.0f}.cmd"
    with open(cmd_file, "w") as fh:
        for i, c in enumerate(cx):
            fh.write(f"{i / fps:.4f} crop x {int(c - cw / 2) // 2 * 2};\n")
    rot = f"rotate={-math.radians(tilt):.5f}:fillcolor=black@0:ow=iw:oh=ih," if abs(tilt) > 0.3 else ""
    # zoom past the rotation's black corners
    vf = (f"{rot}sendcmd=f='{cmd_file}',crop={cw}:{ch}:{int(cx[0] - cw / 2) // 2 * 2}:{y},"
          f"scale=1080:1920:flags=lanczos,{GRADE},format=yuv420p")
    enc = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    af = "loudnorm=I=-16:TP=-1.5:LRA=11,afade=t=in:d=0.05"
    sh(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(video),
        "-vf", vf, "-af", af] + enc + [str(out_v)])
    # 16:9 court view: full width band around the court, no sky, no dirt
    cwid = int(W * (1 - 2 * abs(math.tan(math.radians(tilt))) * 9 / 16 - 0.01)) // 2 * 2  # stay clear of rotation corners
    bh = int(cwid * 9 / 16) // 2 * 2
    court_mid = np.nanmedian(box[int(t0 * pose["fps"]):int(t1 * pose["fps"]) + 1, 1]) * H  # head height ~ court band
    by = int(np.clip(court_mid - 0.42 * bh, 0, H - bh)) // 2 * 2
    vf2 = f"{rot}crop={cwid}:{bh}:{(W - cwid) // 2}:{by},scale=1920:1080:flags=lanczos,{GRADE},format=yuv420p"
    sh(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(video),
        "-vf", vf2, "-af", af] + enc + [str(out_h)])
    return {"t0": t0, "t1": t1, "crop": [cw, ch, y], "court_band_y": by}


def render_replay(video, r, box, pose, W, H, fps, out, work):
    """0.5x replay of his hardest swing, tighter crop, no sound."""
    t = r["best_swing_t"]
    if t is None: return False
    t0, t1 = max(0, t - 0.8), t + 0.6
    # frame the whole swing window, not just the contact frame, so the follow-through stays in shot
    seg = box[int(t0 * pose["fps"]):int(t1 * pose["fps"]) + 1]
    x0, x1 = np.nanmin(seg[:, 0]) * W, np.nanmax(seg[:, 2]) * W
    y0, y1 = np.nanmin(seg[:, 1]) * H, np.nanmax(seg[:, 3]) * H
    hh = np.nanmedian(seg[:, 3] - seg[:, 1]) * H
    ch = int(np.clip(max(hh * 2.2, (y1 - y0) * 1.5, (x1 - x0) * 1.35 * 16 / 9), 0.30 * H, 0.75 * H)) // 2 * 2
    cw = int(ch * 9 / 16) // 2 * 2
    cx = int(np.clip((x0 + x1) / 2 - cw / 2, 0, W - cw)) // 2 * 2
    cy = int(np.clip(y1 - 0.80 * ch, 0, H - ch)) // 2 * 2
    vf = (f"crop={cw}:{ch}:{cx}:{cy},scale=1080:1920:flags=lanczos,{GRADE},setpts=2.0*PTS,"
          f"fade=t=in:d=0.12,fade=t=out:st={2 * (t1 - t0) - 0.12:.2f}:d=0.12,format=yuv420p")
    sh(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(video),
        "-f", "lavfi", "-t", f"{2 * (t1 - t0):.2f}", "-i", "anullsrc=r=48000:cl=stereo",
        "-vf", vf, "-map", "0:v", "-map", "1:a", "-r", str(round(fps)), "-shortest", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", str(out)])
    return True


def concat(parts, out, work):
    lst = work / (out.stem + ".txt")
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    sh(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", "60", "-c:a", "aac", "-b:a", "192k",
        "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(out)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", help="tennis video; omit to use your newest video in Downloads, Desktop or Movies")
    ap.add_argument("-o", "--out", default=None); ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    if a.video:
        video = Path(a.video).expanduser().resolve()
        if not video.exists():
            sys.exit(f"No video at {video}. Pass the path to a .mov or .mp4, or run with no argument to use your newest video.")
    else:
        found = [f for d in ("~/Downloads", "~/Desktop", "~/Movies") for f in Path(d).expanduser().glob("*")
                 if f.suffix.lower() in {".mov", ".mp4", ".m4v"} and "highlights" not in f.name]
        if not found:
            sys.exit("No videos found in Downloads, Desktop or Movies. Pass a path: python rallycut.py /path/to/video.mov")
        video = max(found, key=lambda f: f.stat().st_mtime).resolve()
        print(f"Using your newest video: {video}")
    out = Path(a.out or video.with_name(video.stem + " highlights")).expanduser(); out.mkdir(parents=True, exist_ok=True)
    work = out / ".work"; work.mkdir(exist_ok=True)
    W, H, fps, dur = probe(video)
    pose_file = work / "pose.json"
    if not pose_file.exists():
        sh([sys.executable, str(HERE / "pose.py"), str(video), str(pose_file)])
    pose = json.load(open(pose_file))
    t_hit, c_hit = strikes(video, work)
    box, kp = track_player(pose)
    t_sw, s_sw, _, move = swings(pose, box, kp)
    rs = rallies(t_hit, c_hit, t_sw, s_sw, move, pose["fps"])
    tilt = horizon_tilt(video, W, H, work)
    print(f"{len(t_hit)} strike sounds, {len(t_sw)} swings, {len(rs)} rallies, horizon tilt {tilt:+.2f}°")
    top = sorted(sorted(rs, key=lambda r: -r["score"])[:a.top], key=lambda r: r["start"])
    vparts, hparts = [], []
    (out / "rallies").mkdir(exist_ok=True)
    for k, r in enumerate(top, 1):
        tag = f"{k:02d} at {int(r['start'] // 60)}m{int(r['start'] % 60):02d}s, {r['his_shots']} of his shots"
        v, h, rp = out / "rallies" / f"{tag} vertical.mp4", work / f"{k:02d}_h.mp4", work / f"{k:02d}_replay.mp4"
        r["render"] = render_rally(video, r, box, pose, W, H, fps, tilt, v, h, work)
        vparts.append(v); hparts.append(h)
        if render_replay(video, r, box, pose, W, H, fps, rp, work): vparts.append(rp)
        print(f"  rally {k}: {r['start']:.1f}-{r['end']:.1f}s, {r['his_shots']} of his shots, score {r['score']}", flush=True)
    concat(vparts, out / f"{video.stem} highlights vertical.mp4", work)
    concat(hparts, out / f"{video.stem} highlights court.mp4", work)
    json.dump({"video": str(video), "tilt": tilt, "all": rs, "picked": top,
               "strikes": t_hit.round(2).tolist(), "swings": np.round(t_sw, 2).tolist()}, open(out / "rallies.json", "w"), indent=1)
    print("done →", out)


if __name__ == "__main__":
    main()
