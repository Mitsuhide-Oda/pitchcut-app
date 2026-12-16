"""見本(records.csv と result.json)を、今の形式で作り直す。中身は作り物。python docs/examples/make_examples.py"""
import csv, io, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import exchange as X
HEAD = ["日付", "イニング", "番号", "投手", "打者名", "打者左右", "球種", "コース番号", "結果", "備考"]
ROWS = [["2026/03/06", "1回裏", 1, "山田 太郎", "佐藤", "右", "ストレート", 13, "見逃しストライク", ""],
        ["2026/03/06", "1回裏", 2, "山田 太郎", "佐藤", "右", "スライダー", 24, "空振り", ""],
        ["2026/03/06", "1回裏", 3, "山田 太郎", "鈴木", "左", "カーブ", 17, "ゴロ", "二ゴロ"]]
GAME = "2026_03_06_相手校"; V = GAME + "_1回裏.mov"
b = io.StringIO(newline=""); csv.writer(b).writerows([HEAD] + ROWS)
raw = b"\xef\xbb\xbf" + b.getvalue().encode()
open(os.path.join(HERE, "records.csv"), "wb").write(raw)
recs, warn = X.parse_records(raw); assert not warn


def track(t, kmh, n, part=False):
    pts = [[round(t + .334 + i / 30, 3), round(.1 + .6 * i / 13, 4), round(.55 + .0004 * i * i - .001 * i, 4)] for i in range(n + 1)]
    return {"release": round(t + .3, 2), "kmh": kmh, "pts": pts, **({"part": True} if part else {})}


P = [{"name": V, "t": 12.4, "start": 8.9, "track": track(12.4, 121, 13), "mech": {"top_h": .74, "elb_p": -.2, "rel_h": .4, "stride": .6, "conf": .8}},
     {"name": V, "t": 27.1, "start": 23.6, "track": track(27.1, 108, 9, True)}, {"name": V, "t": 41.8, "start": 38.3}]
R = [{**{k: p[k] for k in ("name", "t", "start")}, "type": r["type"], "cell": r["cell"], "added": i == 2} for i, (p, r) in enumerate(zip(P, recs[0]["rows"]))]
st = {"job": {"date": "2026/03/06", "inning": "1回裏", "pitcher": "山田 太郎", "throws": "右"},
      "result": {"videos": [{"video": V, "rotate": None}], "pitches": P, "lead": 4}, "review": {"pitches": R}}
e = X.export_inning(st, GAME, X.find_records(recs, "2026/03/06", "1回裏", GAME, "山田太郎"))
t = re.sub(r"\[\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\s*\]", r"[\1, \2, \3]", json.dumps(e, ensure_ascii=False, indent=1))
assert json.loads(t) == e
open(os.path.join(HERE, "result.json"), "w", encoding="utf-8", newline="\n").write(t + "\n")

# 説明書にない項目がないかを確かめる
doc = open(os.path.join(HERE, "..", "FORMAT.md"), encoding="utf-8").read(); keys = set()
def walk(x):
    for k, v in x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ():
        if isinstance(x, dict): keys.add(k)
        walk(v)
walk(e)
miss = [k for k in sorted(keys) if f"`{k}" not in doc and f".{k}`" not in doc]
print("説明書にない項目:", miss or "なし"); sys.exit(bool(miss))
