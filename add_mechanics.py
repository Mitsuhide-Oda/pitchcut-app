"""解析済みの結果に、1球ごとの投球動作の数字を後から足す。python add_mechanics.py [結果フォルダ...] [--redo]"""
import glob, json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import balltrack, mechanics
DATA = os.path.join(os.environ["LOCALAPPDATA"], "pitchcut-private" if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ikkyu.py")) else "pitchcut")
redo = "--redo" in sys.argv
dirs = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(glob.glob(os.path.join(DATA, "runs", "*")))
body = mechanics.make_body()
for d in dirs:
    f = os.path.join(d, "result.json")
    if not os.path.exists(f): continue
    r = json.load(open(f, encoding="utf-8")); n = m = 0; t0 = time.time()
    for v in r["videos"]:
        ps = [p for p in r["pitches"] if p["name"] == v["video"] and (redo or "mech" not in p)]
        if not ps or not os.path.exists(v.get("path", "")): continue
        try:
            size = balltrack.probe(v["path"])
        except Exception as e:
            print(f"{os.path.basename(d)} {v['video']}: 動画の情報を読めませんでした({e})", flush=True); continue
        W = size[1] if v.get("rotate") in ("ccw", "cw") else size[0]
        # ボールの軌跡でリリースが分かる球を先に測り、投げる腕を決めてから残りを測る
        ps.sort(key=lambda p: not (p.get("track") or {}).get("release"))
        arms = [x["arm"] for x in (q.get("mech") for q in r["pitches"] if q["name"] == v["video"]) if x]
        for p in ps:
            hint = max(set(arms), key=arms.count) if arms and not (p.get("track") or {}).get("release") else None
            try:
                p["mech"] = mechanics.measure_pitch(v["path"], v, p, body, size, W, hint)
            except Exception as e:
                p["mech"] = None
            if p["mech"] and (p.get("track") or {}).get("release"): arms.append(p["mech"]["arm"])
            m += 1; n += bool(p["mech"])
    if m:
        json.dump(r, open(f + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=1); os.replace(f + ".tmp", f)
        print(f"{os.path.basename(d)} {n}/{m} {time.time() - t0:.0f}s", flush=True)
