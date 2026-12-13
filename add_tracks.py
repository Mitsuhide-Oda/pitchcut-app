"""解析済みの結果に、あとから投球の軌跡を足す(軌跡のない球だけ)。python add_tracks.py [結果フォルダ...]"""
import glob, json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import balltrack
RUNS = os.path.join(os.environ["LOCALAPPDATA"], "pitchcut", "runs")
retry = "--retry" in sys.argv   # 取れなかった球(track が空)ももう一度試す
dirs = [a for a in sys.argv[1:] if a != "--retry"] or sorted(glob.glob(os.path.join(RUNS, "*")))
for d in dirs:
    f = os.path.join(d, "result.json")
    if not os.path.exists(f): continue
    r = json.load(open(f, encoding="utf-8"))
    todo = [p for p in r["pitches"] if "track" not in p or (retry and not p["track"])]
    if not todo: continue
    t0 = time.time(); n = 0
    for v in r["videos"]:
        ps = [p for p in todo if p["name"] == v["video"]]
        if not ps or not os.path.exists(v.get("path", "")): continue
        tr = balltrack.track_pitches(v["path"], [p["t"] for p in ps], v.get("rotate"), balltrack.mounds_of(v))
        for p, x in zip(ps, tr):
            p["track"] = x or None; n += bool(x)
    with open(f + ".tmp", "w", encoding="utf-8") as fo:
        json.dump(r, fo, ensure_ascii=False, indent=1)
    os.replace(f + ".tmp", f)
    print(f"{os.path.basename(d)} {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
