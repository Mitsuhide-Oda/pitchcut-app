"""軌跡のある球に、コースの高さ(打者の体に対するボールの高さ)を後から足す。python add_zones.py [結果フォルダ...]"""
import glob, json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import balltrack, pitchcut
from rtmlib import Body
DATA = os.path.join(os.environ["LOCALAPPDATA"], "pitchcut-private" if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ikkyu.py")) else "pitchcut")
det, pose = pitchcut.model_paths()
body = Body(det=det, det_input_size=(416, 416), pose=pose, pose_input_size=(192, 256), mode="lightweight", backend="onnxruntime", device="cpu")
for d in sys.argv[1:] or sorted(glob.glob(os.path.join(DATA, "runs", "*"))):
    f = os.path.join(d, "result.json")
    if not os.path.exists(f): continue
    r = json.load(open(f, encoding="utf-8")); n = m = 0; t0 = time.time()
    for v in r["videos"]:
        ps = [p for p in r["pitches"] if p["name"] == v["video"] and p.get("track") and "zone" not in p["track"]]
        if not ps or not os.path.exists(v.get("path", "")): continue
        try:
            size = balltrack.probe(v["path"])
        except Exception as e:
            print(f"{os.path.basename(d)} {v['video']}: 動画の情報を読めませんでした({e})", flush=True); continue
        for p in ps:
            try:
                p["track"]["zone"] = balltrack.batter_body(v["path"], p["track"], v.get("rotate"), body, size)
            except Exception as e:
                p["track"]["zone"] = None
            m += 1; n += bool(p["track"]["zone"])
    if m:
        json.dump(r, open(f + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=1); os.replace(f + ".tmp", f)
        print(f"{os.path.basename(d)} {n}/{m} {time.time() - t0:.0f}s", flush=True)
