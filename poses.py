"""1球ごとの投手の骨格(リリースの前1.6秒〜後0.4秒)を、結果のフォルダの pose.json に残す。
映像に重ねる表示と、2球の重ね比べに使う。解析のときに一緒に作り、前の結果には後から足せる。
  python poses.py [結果フォルダ...]   なければ全部の結果
pose.json: {"ver": 1, "pitches": {"動画名|時刻": {"t": 最初のコマの時刻, "fps", "xy": [コマごとに 17点×(x, y)。画面の幅・高さを 10000 とする。見えない点は -1],
            "ev": {"lift", "plant", "top", "rel": 時刻}, "arm": 投げる腕, "dir": ホームの向き(右なら 1), "gy": 地面の高さ, "stand": 立ったときの鼻〜足首, "foot": 軸足の位置, "wh": 画面の大きさ}}}
測れなかった球は {} を入れておく(開くたびに取り直さないように)"""
import json, os, sys, time

VER = 1
PRE = 0.3   # 軌跡(balltrack)が球の時刻の何秒前から読むか
SCORE = 0.3   # これより自信のない点は描かない


def key(p):
    return f"{p['name']}|{float(p['t']):.2f}"


def pack(ts, xy, sc, W, H, il, ip, hi, ir, release, arm, d, gy, stand, foot):
    """mechanics.measure の途中の値を、小さい整数の形にする"""
    n = lambda v, s: int(round(float(v) / s * 10000))
    rows = []
    for a, s in zip(xy, sc):
        r = []
        for (x, y), c in zip(a, s):
            r += [n(x, W), n(y, H)] if c >= SCORE else [-1, -1]
        rows.append(r)
    t = lambda i: round(float(ts[i]), 3)
    return {"t": round(float(ts[0]), 3), "fps": round(float((len(ts) - 1) / (ts[-1] - ts[0])), 3), "xy": rows,
            "ev": {"lift": t(il), "plant": t(ip), "top": t(hi), "rel": round(float(release), 3)}, "arm": arm, "dir": int(d),
            "gy": n(gy, H), "stand": n(stand, H), "foot": n(foot, W), "wh": [W, H]}


def settle(video, p, s):
    """コマの時刻を動画の本当の時刻に合わせる(解析の時刻は、読み始めのコマまでの端数だけ早い)"""
    import balltrack
    if not s or "lag" in s: return s
    a = balltrack.lag(video, s["t"]); b = a
    tr = p.get("track") or {}
    if tr.get("release") and tr.get("pts"):   # リリースは軌跡の側の読み始めに合わせる
        t0 = max(float(p["t"]) - PRE, 0); k = (tr["pts"][0][0] - t0) * s["fps"]
        if abs(k - round(k)) < 0.1: b = balltrack.lag(video, t0)
    s["t"] = round(s["t"] + a, 3); s["lag"] = round(a, 3)
    s["ev"] = {k: round(v + (b if k == "rel" else a), 3) for k, v in s["ev"].items()}
    return s


def load(out):
    try:
        with open(os.path.join(out, "pose.json"), encoding="utf-8") as f: d = json.load(f)
        return d["pitches"] if d.get("ver") == VER else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def save(out, ps):
    f = os.path.join(out, "pose.json"); tmp = f"{f}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as h: json.dump({"ver": VER, "pitches": ps}, h, ensure_ascii=False, separators=(",", ":"))
    for i in range(20):   # 画面が読んでいる最中は置き換えられないので、少し待つ
        try:
            return os.replace(tmp, f)
        except PermissionError:
            time.sleep(0.1)
    os.remove(tmp)


def pitches_of(out):
    """(結果, 球の一覧)。確認画面で手で足した球も入れ、外した球は除く"""
    def rd(n):
        try:
            with open(os.path.join(out, n), encoding="utf-8") as f: return json.load(f)
        except (OSError, ValueError):
            return None
    res, rv = rd("result.json"), rd("review.json") or {}
    if not res: return None, []
    ps = {key(p): p for p in res.get("pitches", [])}
    for p in rv.get("pitches") or []:
        if p.get("del"): ps.pop(key(p), None)
        elif p.get("added"): ps.setdefault(key(p), p)
    return res, list(ps.values())


def missing(out):
    have = load(out)
    return [key(p) for p in pitches_of(out)[1] if key(p) not in have]


def run(out, body=None, tell=lambda done, total: None):
    """まだ骨格のない球を測って足す。1球ごとに保存する"""
    import balltrack, mechanics
    res, ps = pitches_of(out)
    have = load(out)
    todo = [p for p in ps if key(p) not in have]
    if not todo: return 0
    arms = [p["mech"]["arm"] for p in ps if p.get("mech")]
    hint = max(set(arms), key=arms.count) if arms else None
    vids = {v["video"]: v for v in res.get("videos", [])}
    size = {}; n = 0
    tell(0, len(todo))
    for i, p in enumerate(todo):
        v = vids.get(p["name"])
        if not v or not os.path.exists(v.get("path", "")): continue   # 元の動画がないときは残さない(戻ってきたら測れるように)
        body = body or mechanics.make_body()
        try:
            if v["path"] not in size: size[v["path"]] = balltrack.probe(v["path"])
            s = size[v["path"]]; W = s[1] if v.get("rotate") in ("ccw", "cw") else s[0]
            exact = (p.get("track") or {}).get("release")
            m = mechanics.measure_pitch(v["path"], v, p, body, s, W, None if exact else hint, keep=True)
        except Exception as e:
            print(f"骨格: {key(p)}: {e}", flush=True); m = None
        have[key(p)] = settle(v["path"], p, (m or {}).get("_pose")) or {}
        n += bool(have[key(p)])
        save(out, have); tell(i + 1, len(todo))
    return n


if __name__ == "__main__":
    import glob
    sys.stdout.reconfigure(encoding="utf-8")
    import mechanics
    from datadir import DATA
    body = mechanics.make_body()
    for d in sys.argv[1:] or sorted(glob.glob(os.path.join(DATA, "runs", "*"))):
        t0, m = time.time(), len(missing(d))
        if m: print(f"{os.path.basename(d)} {run(d, body)}/{m} {time.time() - t0:.0f}秒", flush=True)
