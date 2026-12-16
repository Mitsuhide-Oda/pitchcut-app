"""解析済みの結果に、あとから投球の軌跡を足す(軌跡のない球だけ)。python add_tracks.py [--retry | --all] [結果フォルダ...]
--all: 軌跡の取り方を変えたときに、全部の球を取り直す(元の result.json は result.json.bak_tracks に控える。コースの高さは add_zones.py で付け直す)。
--retry: 前に取れなかった球も、もう一度試す"""
import glob, json, os, shutil, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import balltrack
from datadir import RUNS
retry = "--retry" in sys.argv   # 取れなかった球(track が空)ももう一度試す
redo = "--all" in sys.argv
dirs = [a for a in sys.argv[1:] if a not in ("--retry", "--all")] or sorted(glob.glob(os.path.join(RUNS, "*")))
for d in dirs:
    f = os.path.join(d, "result.json")
    if not os.path.exists(f): continue
    r = json.load(open(f, encoding="utf-8"))
    todo = [p for p in r["pitches"] if redo or "track" not in p or (retry and not p["track"])]
    if not todo: continue
    if redo: shutil.copy2(f, f + (".bak_tracks" if not os.path.exists(f + ".bak_tracks") else time.strftime(".bak_tracks_%Y%m%d_%H%M%S")))
    t0 = time.time(); n = 0
    for v in r["videos"]:
        ps = [p for p in todo if p["name"] == v["video"]]
        if not ps or not os.path.exists(v.get("path", "")): continue
        if not balltrack.mounds_of(v): print(f"    {v['video']}: マウンドの位置がないので飛ばします", flush=True); continue
        bad = []
        tr = balltrack.track_pitches(v["path"], [p["t"] for p in ps], v.get("rotate"), balltrack.mounds_of(v), print, failed=bad,
                                     known=[] if redo else [(p["t"], p["track"]["home"], p["track"]) for p in r["pitches"] if p["name"] == v["video"] and (p.get("track") or {}).get("home")])
        for i, (p, x) in enumerate(zip(ps, tr)):
            if not x and i in bad: continue   # エラーで調べられなかった球は、前の線を残す
            p["track"] = x or None; n += bool(x)
    with open(f + ".tmp", "w", encoding="utf-8") as fo:
        json.dump(r, fo, ensure_ascii=False, indent=1)
    os.replace(f + ".tmp", f)
    print(f"{os.path.basename(d)} {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
