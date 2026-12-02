"""Pass 1 (vision): run YOLO pose on a downscaled stream, save every person box + keypoints."""
import subprocess, sys, json, numpy as np
from ultralytics import YOLO

def probe(path):
    out = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=width,height:stream_side_data=rotation","-of","json",path])
    s = json.loads(out)["streams"][0]
    w,h = s["width"], s["height"]
    rot = abs(int(next((d.get("rotation",0) for d in s.get("side_data_list",[])), 0)))
    return (h,w) if rot in (90,270) else (w,h)

def run(path, out, fps=15, long_side=1280, model="yolo11m-pose.pt"):
    """Checkpoints every 40 s of video to <out>.part, so a crash resumes where it stopped."""
    import os
    W,H = probe(path)
    sc = long_side/max(W,H); w,h = int(W*sc)//2*2, int(H*sc)//2*2
    part = out + ".part"
    frames = json.load(open(part))["frames"] if os.path.exists(part) else []
    i = len(frames); start = i/fps
    if i: print(f"resuming at {start:.0f}s", flush=True)
    cmd = ["ffmpeg","-v","error","-ss",f"{start:.3f}","-i",path,"-vf",f"fps={fps},scale={w}:{h}",
           "-f","rawvideo","-pix_fmt","bgr24","-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w*h*3)
    m = YOLO(model)
    while True:
        buf = p.stdout.read(w*h*3)
        if len(buf) < w*h*3: break
        img = np.frombuffer(buf,np.uint8).reshape(h,w,3)
        r = m.predict(img, imgsz=960, conf=0.25, classes=[0], verbose=False, device="mps")[0]
        dets=[]
        if r.boxes is not None and len(r.boxes):
            for b,c,k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()):
                dets.append({"box":(b/[w,h,w,h]).round(5).tolist(),"conf":round(float(c),3),
                             "kp":np.c_[k[:,0]/w,k[:,1]/h,k[:,2]].round(4).tolist()})
        frames.append({"t":round(i/fps,4),"dets":dets}); i+=1
        if i % 600 == 0:
            json.dump({"fps":fps,"frames":frames}, open(part,"w")); print(f"{i/fps:.0f}s", flush=True)
    json.dump({"fps":fps,"W":W,"H":H,"frames":frames}, open(out,"w"))
    if os.path.exists(part): os.remove(part)
    print("done", i, "frames", flush=True)

if __name__=="__main__":
    run(sys.argv[1], sys.argv[2])
