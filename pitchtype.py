"""投球の軌跡(球速と曲がり)から球種の候補を出す。決まった境目は持たず、これまでに球種を入れた球から学ぶ。
新しい球種も、何球か入れれば(MIN_EXAMPLES 球)候補に出るようになる。"""
import glob, json, os
import numpy as np

MIN_EXAMPLES = 3   # 球種ごとにこれだけ例がそろったら候補に出す
K = 7              # 近い順に何球を見るか
SCALE = (8.0, 0.03)   # 球速 8km/h と曲がり 0.03 を同じ重みに


def features(track, w, h):
    """軌跡 → (球速, 曲がり)。曲がりは、リリースからの直線(弦)に対して下へ曲がる量を、時間で正規化した2次の係数で表す"""
    if not track or not track.get("kmh") or len(track.get("pts") or []) < 5:
        return None
    P = np.array(track["pts"], float)
    t = P[:, 0] - P[0, 0]
    x, y = P[:, 1] * w, P[:, 2] * h
    ch = np.array([x[-1] - x[0], y[-1] - y[0]])
    L = np.linalg.norm(ch)
    if L <= 0 or t[-1] <= 0:
        return None
    u = ch / L
    n = np.array([-u[1], u[0]])
    if n[1] < 0: n = -n
    dev = np.stack([x - x[0], y - y[0]], 1) @ n
    bend = float(np.polyfit(t / t[-1], dev / L, 2)[0])
    return float(track["kmh"]), round(bend, 4)


def run_features(res):
    """解析結果の球ごとに (動画名|時刻 → (球速, 曲がり))。軌跡の座標は横長(回転後)の画面に対する割合"""
    out = {}
    for p in res.get("pitches", []):
        f = features(p.get("track"), 16, 9)
        if f: out[key(p)] = f
    return out


def key(p):
    return f'{p["name"]}|{float(p["t"]):.2f}'


def examples(runs_dir, pitcher, seed=None):
    """球種を入れた球の (球速, 曲がり, 球種, キー)。同じ投手の結果だけ使う。
    seed: 前もって用意した例のファイル(アプリで入れた球と同じ球があれば、アプリの入力を優先)"""
    ex = []
    for d in glob.glob(os.path.join(runs_dir, "*")):
        try:
            job = json.load(open(os.path.join(d, "job.json"), encoding="utf-8"))
            if (job.get("pitcher") or "") != (pitcher or ""):
                continue
            rv = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
            res = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
        except (OSError, ValueError):
            continue
        feats = run_features(res)
        for p in rv.get("pitches", []):
            if p.get("type") and not p.get("del") and key(p) in feats:
                ex.append((*feats[key(p)], p["type"], os.path.basename(d) + "/" + key(p)))
    if seed and os.path.exists(seed) and not pitcher:
        have = {e[3] for e in ex}
        ex += [tuple(e) for e in json.load(open(seed, encoding="utf-8")) if e[3] not in have]
    return ex


def suggest(ex, feats, run_id):
    """各球の候補 {キー: {"type", "conf", "kmh", "bend"}}。自分自身の入力は使わない"""
    counts = {}
    for e in ex: counts[e[2]] = counts.get(e[2], 0) + 1
    ok = [e for e in ex if counts[e[2]] >= MIN_EXAMPLES]
    out = {}
    for k, (kmh, bend) in feats.items():
        r = {"kmh": kmh, "bend": bend}
        cand = [e for e in ok if e[3] != f"{run_id}/{k}"]
        if len({e[2] for e in cand}) >= 1 and cand:
            d = np.array([np.hypot((e[0] - kmh) / SCALE[0], (e[1] - bend) / SCALE[1]) for e in cand])
            idx = np.argsort(d)[:K]
            votes = {}
            for i in idx: votes[cand[i][2]] = votes.get(cand[i][2], 0) + 1 / (1 + d[i])
            t = max(votes, key=votes.get)
            r.update(type=t, conf=round(votes[t] / sum(votes.values()), 2))
        out[k] = r
    return out
