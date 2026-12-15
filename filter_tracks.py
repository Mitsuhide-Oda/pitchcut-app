"""保存済みの軌跡のうち、なめらかさの基準(balltrack.smooth_ok)に合わないものを消す"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import balltrack
RUNS = os.path.join(os.environ["LOCALAPPDATA"], "pitchcut", "runs")
tot = bad = 0
for f in sorted(glob.glob(os.path.join(RUNS, "*", "result.json"))):
    r = json.load(open(f, encoding="utf-8")); ch = False
    sizes = {}
    for v in r.get("videos", []):   # 軌跡は 0〜1 で保存しているので、作ったときと同じ画素の座標に戻して判定する
        try:
            w, h = balltrack.probe(v["path"])[:2]
            sizes[v["video"]] = (h, w) if v.get("rotate") in ("ccw", "cw") else (w, h)
        except Exception:
            pass
    for p in r["pitches"]:
        tr = p.get("track")
        if not tr: continue
        tot += 1
        W, H = sizes.get(p.get("name"), (1920, 1080))
        sc = balltrack.scale_of(W, H)
        px = [[q[0], q[1] * W * sc, q[2] * H * sc] for q in tr["pts"]]
        if not balltrack.smooth_ok(px) or not (tr.get("kmh") and 60 <= tr["kmh"] <= 165):
            p["track"] = None; bad += 1; ch = True
    if ch:
        json.dump(r, open(f + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=1); os.replace(f + ".tmp", f)
print(f"軌跡 {tot} 本のうち {bad} 本を外しました")
