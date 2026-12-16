"""投球の軌跡(球速と曲がり)から球種の候補を出す。決まった境目は持たず、これまでに球種を入れた球から学ぶ。
新しい球種も、何球か入れれば(MIN_EXAMPLES 球)候補に出るようになる。"""
import glob, json, os
import numpy as np

MIN_EXAMPLES = 3   # 球種ごとにこれだけ例がそろったら候補に出す
K = 7              # 近い順に何球を見るか
BASE_MAX = 0.02   # 速い球の基準の曲がりが、ほかの回よりこれ以上大きければ使わない(速い球の曲がりは、試合が変わっても 0.058〜0.061)
SCALE = (8.0, 0.03)   # 球速 8km/h と曲がり 0.03 を同じ重みに


def features(track, w, h):
    """軌跡 → (球速, 曲がり)。曲がりは、リリースからの直線(弦)に対して下へ曲がる量を、時間で正規化した2次の係数で表す。
    途中までしか追えていない軌跡(part)は、曲がりが小さめにずれるので使わない"""
    if not track or track.get("part") or not track.get("kmh") or len(track.get("pts") or []) < 5:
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


def base(feats):
    """そのイニングの速い球の (球速, 曲がり)。カメラの位置や日によるずれを除くための基準(球種の入力は使わない)。
    軌跡の取れた球が5球なければ None"""
    if len(feats) < 5: return None
    A = np.array(list(feats.values()), float)
    return [round(float(x), 4) for x in np.median(A[A[:, 0] >= np.median(A[:, 0])], axis=0)]


def key(p):
    return f'{p["name"]}|{float(p["t"]):.2f}'


def _nk(name):
    return "".join((name or "").split())


def examples(runs_dir, pitcher, seed=None):
    """球種を入れた球の (球速, 曲がり, 球種, キー, そのイニングの基準)。同じ投手の結果だけ使う。
    seed: 前もって用意した例のファイル(アプリで入れた球と同じ球があれば、アプリの入力を優先)"""
    ex = []
    for d in glob.glob(os.path.join(runs_dir, "*")):
        try:
            job = json.load(open(os.path.join(d, "job.json"), encoding="utf-8"))
            if _nk(job.get("pitcher")) != _nk(pitcher):
                continue
            rv = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
            res = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
        except (OSError, ValueError):
            continue
        feats = run_features(res); b = base(feats)
        for p in rv.get("pitches", []):
            if p.get("type") and not p.get("del") and key(p) in feats:
                ex.append((*feats[key(p)], p["type"], os.path.basename(d) + "/" + key(p), b))
    if seed and os.path.exists(seed) and not pitcher:
        have = {e[3] for e in ex}
        ex += [tuple(e) for e in json.load(open(seed, encoding="utf-8")) if e[3] not in have]
    return ex


def suggest(ex, feats, run_id):
    """各球の候補 {キー: {"type", "conf", "kmh", "bend"}}。自分自身の入力は使わない。
    球種ごとに球速と曲がりの平均・ばらつきを求め、いちばん当てはまる球種を選ぶ(数の多い球種に引っぱられない)"""
    S = np.array(SCALE)
    # 球速と曲がりは、そのイニングの速い球との差で比べる。球が少なくて基準を決められない回は、ほかの回の基準のまんなかを使う
    refs = [e[4] for e in ex if len(e) > 4 and e[4]]
    usual = np.median(refs, axis=0) if refs else np.zeros(2)
    # 変化球ばかりの回は、変化球が「速い球」に見えてしまう。基準の曲がりがふだんより大きい回も、まんなかを使う
    of = lambda b: np.array(b, float) if b and refs and b[1] - usual[1] <= BASE_MAX else usual
    here = of(base(feats))
    out = {}
    for k, (kmh, bend) in feats.items():
        r = {"kmh": kmh, "bend": bend}
        by = {}
        for e in ex:
            if e[3] != f"{run_id}/{k}": by.setdefault(e[2], []).append(np.array(e[:2], float) - of(e[4] if len(e) > 4 else None))
        sc = {}
        for t, a in by.items():
            if len(a) < MIN_EXAMPLES: continue
            a = np.array(a) / S
            m, sd = a.mean(0), np.maximum(a.std(0), 0.5)
            z = ((np.array([kmh, bend]) - here) / S - m) / sd
            sc[t] = float(-0.5 * (z ** 2).sum() - np.log(sd).sum())
        if sc:
            t = max(sc, key=sc.get)
            p = np.exp(np.array(list(sc.values())) - sc[t])
            r.update(type=t, conf=round(float(1 / p.sum()), 2))
        out[k] = r
    return out


# ---------- コースの高さ ----------
# z: 打者の膝=0、肩と腰の中間=1 としたボールの高さ(balltrack.batter_body)。コース表の行 0(高めのボール)〜4(低めのボール)
MIN_HEIGHT_EXAMPLES = 15


def prior_row(z):
    """入力した球が少ないうちの目安: 膝〜(肩と腰の中間)をストライクゾーンとして3等分"""
    return 0 if z >= 1.0 else 1 if z >= 0.67 else 2 if z >= 0.33 else 3 if z >= 0 else 4


def height_examples(runs_dir, pitcher):
    ex = []
    for d in glob.glob(os.path.join(runs_dir, "*")):
        try:
            job = json.load(open(os.path.join(d, "job.json"), encoding="utf-8"))
            if _nk(job.get("pitcher")) != _nk(pitcher):
                continue
            rv = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
            res = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
        except (OSError, ValueError):
            continue
        zs = {key(p): p["track"]["zone"]["z"] for p in res.get("pitches", []) if (p.get("track") or {}).get("zone")}
        for p in rv.get("pitches", []):
            if p.get("cell") is not None and p.get("cell") != "" and not p.get("del") and key(p) in zs:
                ex.append((zs[key(p)], int(p["cell"]) // 5, os.path.basename(d) + "/" + key(p)))
    return ex


def suggest_rows(ex, res, run_id):
    """球ごとのコース表の行の候補 {キー: 行}"""
    out = {}
    for p in res.get("pitches", []):
        zn = (p.get("track") or {}).get("zone")
        if not zn: continue
        z, k = zn["z"], key(p)
        cand = [e for e in ex if e[2] != f"{run_id}/{k}"]
        if len(cand) >= MIN_HEIGHT_EXAMPLES:
            near = sorted(cand, key=lambda e: abs(e[0] - z))[:K]
            out[k] = int(np.median([e[1] for e in near]))
        else:
            out[k] = prior_row(z)
    return out
