"""投球の軌跡を動画から取る。カメラは固定(手ぶれは補正)なので、3コマ差分で動く小さな明るい点を拾い、
マウンドからホームへ向かう点列をつなぐ。結果は確認画面で動画に重ねて描くのと、リリース時刻・球速の目安に使う。"""
import json, os, subprocess
import numpy as np, cv2

SC = 0.75            # 処理する大きさ(1920 幅なら 1440)
MOUND_HOME_M = 18.44  # 投手板から本塁まで(m)
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def probe(video):
    """(幅, 高さ, fps)。幅と高さは、回転情報(縦向きで撮った iPhone の動画など)に従って回した後のもの"""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
                        "-of", "json", video], capture_output=True, text=True, creationflags=NOWIN)
    s = json.loads(p.stdout)["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    rot = [d.get("rotation") for d in s.get("side_data_list", []) if "rotation" in d] or [(s.get("tags") or {}).get("rotate")]
    try:
        quarter = round(float(rot[0] or 0)) % 180 == 90
    except (TypeError, ValueError):
        quarter = False
    return (s["height"], s["width"], num / den) if quarter else (s["width"], s["height"], num / den)


def lag(video, t0):
    """-ss t0 で読んだ最初のコマの本当の時刻と t0 の差(秒)。読めなければ 0"""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", f"{max(t0 - 0.1, 0):.3f}%{t0 + 0.5:.3f}",
                        "-show_entries", "packet=pts_time", "-of", "csv=p=0", video], capture_output=True, text=True, creationflags=NOWIN)
    ts = [float(x.strip(", ")) for x in p.stdout.split() if x.strip(", ").replace(".", "", 1).isdigit()]
    d = min((x - t0 for x in ts if x >= t0 - 0.0005), default=0.0)
    return max(d, 0.0) if d < 0.05 else 0.0


def scale_of(w, h):
    """縮める割合。4K などの大きい動画も、ボールが同じくらいの大きさになるように長い辺を 1440 までにする"""
    return min(SC, 1440 / max(w, h))


def read_gray(video, t0, dur, rotate=None, size=None):
    w, h, fps = size or probe(video)
    if rotate in ("ccw", "cw"): w, h = h, w
    sc = scale_of(w, h); W, H = int(w * sc) // 2 * 2, int(h * sc) // 2 * 2
    vf = {"ccw": "transpose=2,", "cw": "transpose=1,"}.get(rotate or "", "")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t0, 0):.3f}", "-i", video, "-t", f"{dur:.3f}",
                        "-vf", f"{vf}scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, creationflags=NOWIN)
    a = np.frombuffer(r.stdout, np.uint8)
    n = len(a) // (W * H)
    return a[:n * W * H].reshape(n, H, W), fps


def stabilize(F):
    """手ぶれ: 1コマ前との平行移動を位相相関で求めて、最初のコマに合わせる"""
    out, acc = [F[0]], np.zeros(2)
    small = [cv2.resize(f, None, fx=0.25, fy=0.25).astype(np.float32) for f in F]
    # phaseCorrelate は、中で使う計算の大きさが奇数だと毎回半画素ずれる(720p の動画は縦 135 でこれに当たる)。偶数になるところまで端を切る
    def even(n):
        while cv2.getOptimalDFTSize(n) % 2: n -= 1
        return n
    h, w = map(even, small[0].shape); small = [s[:h, :w] for s in small]
    for k in range(1, len(F)):
        (dx, dy), _ = cv2.phaseCorrelate(small[k - 1], small[k])
        acc += (dx * 4, dy * 4)
        M = np.float32([[1, 0, -acc[0]], [0, 1, -acc[1]]])
        out.append(cv2.warpAffine(F[k], M, (F.shape[2], F.shape[1]), borderMode=cv2.BORDER_REPLICATE))
    return np.array(out)


def cands(F, k, thr=12):
    """コマ k で動いている小さな明るい点(人の動きの一部は除く)"""
    a, b, c = F[k - 1].astype(np.int16), F[k].astype(np.int16), F[k + 1].astype(np.int16)
    d = np.minimum(np.abs(b - a), np.abs(b - c))
    loc = cv2.medianBlur(F[k], 7).astype(np.int16)
    m = ((d > thr) & (b - loc > 14) & (b > 120)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    big = cv2.dilate((d > thr).astype(np.uint8), np.ones((5, 5), np.uint8))
    nb, lb, sb, _ = cv2.connectedComponentsWithStats(big, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        f = SC / 0.75   # 大きさの上限は、処理する解像度に合わせる(0.75 のときの値が基準)
        if area > 40 * f * f or w > 10 * f or h > 10 * f: continue
        j = lb[y, x]
        if j and (sb[j][2] > 24 * f or sb[j][3] > 24 * f): continue
        out.append((float(cen[i][0]), float(cen[i][1])))
    return out


def background(F):
    """画素ごとの、ふだんの明るさ(中央値)と、揺れて明るくなる上限(90%点)"""
    G = F[::2]
    med, hi = np.percentile(G, [50, 90], axis=0)
    return med.astype(np.float32), hi.astype(np.float32)


def cands_bg(F, k, bg, thr=12):
    """その場所の揺れの上限からとび抜けて明るい、動く小さな点。揺れる木や建物の前を通るボールを、葉のちらつきと分けて拾う"""
    med, hi = bg
    a, b, c = F[k - 1].astype(np.int16), F[k].astype(np.int16), F[k + 1].astype(np.int16)
    d = np.minimum(np.abs(b - a), np.abs(b - c))
    loc = cv2.medianBlur(F[k], 7).astype(np.int16)
    m = ((b - hi > 12) & (b - med > 20) & (d > thr) & (b - loc > 14) & (b > 110)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    big = cv2.dilate((d > thr).astype(np.uint8), np.ones((5, 5), np.uint8))
    nb, lb, sb, _ = cv2.connectedComponentsWithStats(big, 8)
    f = SC / 0.75; out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 2 or area > 60 * f * f or w > 14 * f or h > 14 * f: continue
        j = lb[y, x]
        if j and (sb[j][2] > 30 * f or sb[j][3] > 30 * f): continue
        out.append((float(cen[i][0]), float(cen[i][1])))
    return out


def home_of(F, mound, k0, other=None):
    """打者のいる場所: 投球後(スイング)の動きが集まる所。マウンドのまわりと奥は除く。
    other: その位置と反対の側だけから探す(手前の走者やベンチの動きを打者と間違えたとき)"""
    e = np.zeros(F.shape[1:], np.float32)
    for k in range(k0 + 8, min(k0 + 34, len(F) - 1)):
        e += cv2.absdiff(F[k], F[k - 1]).astype(np.float32)
    e = cv2.GaussianBlur(e, (0, 0), 25)
    H, W = e.shape
    yy, xx = np.mgrid[0:H, 0:W]
    e[np.hypot(xx - mound[0], yy - mound[1]) < 0.12 * W] = 0
    e[: max(int(mound[1] - 0.05 * H), 0)] = 0
    if other is not None: e[:, xx[0] < mound[0] if other[0] < mound[0] else xx[0] > mound[0]] = 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return np.array([float(x), float(y)])


def smooth_ok(pts):
    """本物の投球は放物線にほぼ乗り、1コマごとの進み方もそろう。フェンスや人の動きを拾った線はがたつく。
    pts: [(秒または k, x, y), ...]"""
    P = np.array(pts, float)
    if len(P) < 5: return False
    t = P[:, 0] - P[0, 0]; x, y = P[:, 1], P[:, 2]
    span = np.hypot(x[-1] - x[0], y[-1] - y[0])
    if span <= 0: return False
    res = max(np.sqrt(np.mean((np.polyval(np.polyfit(t, a, 2), t) - a) ** 2)) for a in (x, y)) / span
    d = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(t), 1e-6)
    return res <= SMOOTH_RES and np.std(d) / np.mean(d) <= 0.4


def link_pitch(C, mound, home):
    """マウンド〜ホームの帯の中で、ホームへ向かう一番長い点列 [(k, x, y)]。ホームの手前で打ち切る"""
    v = home - mound
    L = np.linalg.norm(v)
    if L < 50: return []
    f = v / L
    side = lambda q: abs(q[0] * f[1] - q[1] * f[0])
    best = []
    for k in range(len(C) - 3):
        for (x0, y0) in C[k]:
            p0 = np.array([x0, y0]) - mound
            if not (-20 < p0 @ f < 0.5 * L) or side(p0) > 0.09 * L: continue
            tr = [(k, x0, y0)]
            for kk in range(k + 1, min(k + 25, len(C))):
                px, py = tr[-1][1], tr[-1][2]
                nx = [(x, y) for x, y in C[kk]
                      if 4 < np.array([x - px, y - py]) @ f < 90 and side((x - px, y - py)) < 18
                      and (np.array([x, y]) - mound) @ f < 0.95 * L]
                if nx:
                    x, y = min(nx, key=lambda q: side((q[0] - px, q[1] - py)))
                    tr.append((kk, x, y))
                elif kk - tr[-1][0] > 2:
                    break
            if len(tr) > len(best) and smooth_ok(tr): best = tr
    return best if len(best) >= 5 else []


# 地面に引かれた白いライン(手ぶれ補正のわずかなずれで「動く点」に見えることがある)を見つけるときの条件
TH, MINLEN, FILL, PCT = 10, 0.1, 0.7, 98
PCT2, MINLEN2, FILL2 = 94, 0.15, 0.9

def line_mask(F, tol=4):
    """動かない背景から、地面に引かれた白いライン(長く・まっすぐで・まわりより明るい細い線)だけを見つける"""
    W = F.shape[2]
    bg = np.median(F[::3], axis=0).astype(np.uint8)
    th = cv2.morphologyEx(bg, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    M = np.zeros_like(bg); keep = []
    # 1回目: はっきり白い線。2回目: 薄い線は、しきい値を下げる代わりに、より長く・より途切れないものだけ
    for pct, minlen, fill in ((PCT, MINLEN, FILL), (PCT2, MINLEN2, FILL2)):
        bw = (th > max(TH, np.percentile(th, pct))).astype(np.uint8)
        segs = cv2.HoughLinesP(bw * 255, 1, np.pi / 720, threshold=40, minLineLength=int(minlen * W), maxLineGap=20)
        near = cv2.dilate(bw, np.ones((3, 3), np.uint8))
        if segs is None: continue
        for x1, y1, x2, y2 in segs.reshape(-1, 4):
            n = int(np.hypot(x2 - x1, y2 - y1)); xs = np.linspace(x1, x2, n).astype(int); ys = np.linspace(y1, y2, n).astype(int)
            if np.mean(near[ys, xs]) < fill: continue   # 長さの大半が途切れず白い線だけ(地面の模様や木はまばら)
            keep.append((x1, y1, x2, y2)); cv2.line(M, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2 * tol + 1)
    return M


def quiet(C, shape, cell=None, hits=4):
    """同じ場所で何コマも出る点(木の葉・窓・フェンスのちらつき)を捨てる。ボールは同じ場所を1回しか通らない。
    続くコマ(ボールがゆっくり進むときは同じマスに2〜3コマいる)は1回と数える"""
    H, W = shape
    cell = cell or max(10, round(10 * SC / 0.75))
    last = {}; cnt = {}
    for k, c in enumerate(C):
        for key in set((int(y) // cell, int(x) // cell) for x, y in c):
            if k - last.get(key, -9) > 3: cnt[key] = cnt.get(key, 0) + 1
            last[key] = k
    return [[(x, y) for x, y in c if cnt.get((int(y) // cell, int(x) // cell), 0) < hits] for c in C]

# 本物の投球と見なす条件: 放物線からのずれ(線の長さ比)、1コマごとの進みのがたつき、最少の点数、追い始めの位置(マウンド→打者の何割までか)
RES_MAX, JERK_MAX, MIN_PTS, START_MAX = 0.005, 0.08, 8, 0.3
DROP_MIN = 0.06   # 画面の下へ落ちる量(線の長さ比)。None なら見ない
UP_MAX = 0.09     # 追い始めの点が、マウンド→打者の線より上にあってよい量(線の長さ比)
DENS_MIN, SMOOTH_RES = 0.7, 0.012   # 線の点が見つかったコマの割合の下限、smooth_ok の放物線からのずれの上限

# 上の条件で取れなかった球だけに使う、ゆるい条件: 追い始めと途切れる位置を広げ、端の外れた点を TRIM 個まで切り落とす。
# そのかわり点の数と、見つかったコマの割合はきつくする。なめらかさの条件は変えない
PART_START, PART_END, PART_PTS, PART_DENS, TRIM = 0.4, 0.55, 9, 0.8, 3
ZONE_END = 0.7   # 打者までこの割合より手前で途切れた線からは、コースの高さを出さない(延ばすと1段以上ずれることがある)

def real_pitch(tr, L, skip=None, drop=DROP_MIN, dens=None):
    """本物の投球らしいか。(1) ほとんどのコマで見つかっている(ちらつきを拾った線は飛び飛び)
    (2) 手を離れてから打者まで、画面の下へ落ちる(フェンス沿いのちらつきは横に流れるだけ)。落ち方は線全体を放物線で当てはめて測る"""
    k = np.array([q[0] for q in tr], float); x = np.array([q[1] for q in tr], float); y = np.array([q[2] for q in tr], float)
    span_k = k[-1] - k[0] + 1
    if skip is not None and len(tr) < span_k:   # ラインに重なって見えなかったコマは、見つからなかったコマに数えない
        miss = sorted(set(range(int(k[0]), int(k[-1]) + 1)) - {int(q) for q in k})
        px, py = np.interp(miss, k, x).astype(int), np.interp(miss, k, y).astype(int)
        ok = (px >= 0) & (py >= 0) & (px < skip.shape[1]) & (py < skip.shape[0])
        span_k -= int(np.sum(skip[py[ok], px[ok]] > 0))
    if len(tr) / span_k < (dens or DENS_MIN): return False
    # (3) 放物線にきっちり乗り、1コマごとの進みがなめらかに変わる(ちらつきの線はがたつく)
    span = np.hypot(x[-1] - x[0], y[-1] - y[0])
    res = max(np.sqrt(np.mean((np.polyval(np.polyfit(k, a, 2), k) - a) ** 2)) for a in (x, y)) / span
    d = np.hypot(np.diff(x), np.diff(y)) / np.diff(k)
    if res > RES_MAX or np.std(np.diff(d)) / np.mean(d) > JERK_MAX: return False
    if drop is None: return True
    fit = np.polyval(np.polyfit(k, y, 2), [k[0], k[-1]])
    return (fit[1] - fit[0]) / L >= drop

def link2(C, mound, home, skip=None, up=UP_MAX, drop=DROP_MIN, part=False):
    """マウンド近くから始まり、ホームへ向かってほぼ同じ速さで進む点列。次のコマの位置を予測して、その近くの点だけを取る"""
    v = home - mound; L = np.linalg.norm(v)
    if L < 50: return []
    f = v / L
    side = lambda q: abs(q[0] * f[1] - q[1] * f[0])
    n = np.array([f[1], -f[0]]); n = n if n[1] < 0 else -n   # 線に直角で、画面の上を向く向き
    A = [np.array(c, float).reshape(-1, 2) for c in C]
    best = []
    def trimmed(tr):
        """端の外れた点を切り落とすと本物の投球らしくなるなら、切った線。だめなら []"""
        for a, b in sorted(((a, b) for a in range(TRIM + 1) for b in range(TRIM + 1)), key=sum):
            q = tr[a:len(tr) - b]
            if len(q) < PART_PTS or len(q) <= len(best): continue
            s0, e = np.array(q[0][1:]) - mound, np.array(q[-1][1:]) - mound
            if s0 @ f <= PART_START * L and e @ f >= PART_END * L and side(e) <= 0.10 * L and real_pitch(q, L, skip, drop, PART_DENS) and smooth_ok(q): return q
        return []
    for k in range(len(A) - 3):
        for p0 in A[k]:
            q0 = p0 - mound
            # マウンドは投手の足もと。ボールは手から出るので、遠くから撮って投手が小さいほど線より上から始まる
            if not (-20 < q0 @ f < 0.5 * L) or not (-0.09 * L <= q0 @ n <= up * L): continue
            for dk in (1, 2):
                if k + dk >= len(A) or not len(A[k + dk]): continue
                d = A[k + dk] - p0
                along = d @ f
                ok = (along > 3 * dk) & (along < 0.12 * L * dk) & (np.abs(d[:, 0] * f[1] - d[:, 1] * f[0]) < 0.25 * np.maximum(along, 1) + 4)
                for p1 in A[k + dk][ok]:
                    vel = (p1 - p0) / dk
                    tr = [(k, *p0), (k + dk, *p1)]
                    kk, gap, hidden = k + dk, 0, 0
                    while kk + 1 < len(A) and gap <= 2:
                        kk += 1
                        pred = np.array(tr[-1][1:]) + vel * (kk - tr[-1][0])
                        if (pred - mound) @ f > 0.97 * L: break
                        if len(A[kk]):
                            e = np.hypot(*(A[kk] - pred).T)
                            j = int(np.argmin(e))
                            if e[j] < max(6, 0.35 * np.linalg.norm(vel) * (kk - tr[-1][0])):
                                p = A[kk][j]
                                vel = 0.5 * vel + 0.5 * (p - np.array(tr[-1][1:])) / (kk - tr[-1][0])
                                tr.append((kk, *p)); gap = 0; continue
                        P = np.clip(pred.astype(int), 0, [skip.shape[1] - 1, skip.shape[0] - 1]) if skip is not None else None
                        if P is not None and skip[P[1], P[0]] and hidden < 4: hidden += 1; continue   # ラインに重なって見えないコマは数えない
                        gap += 1
                    if part:
                        best = trimmed(tr) or best; continue
                    e = np.array(tr[-1][1:]) - mound   # 本物の投球は打者の近くまで来る。途中で消える線や、打者の上下へそれる線は別のもの
                    s0 = np.array(tr[0][1:]) - mound   # 途中からしか追えていない線は、遠近のせいで球速がずれる
                    if len(tr) > len(best) and len(tr) >= MIN_PTS and s0 @ f <= START_MAX * L and e @ f >= 0.8 * L and side(e) <= 0.10 * L and real_pitch(tr, L, skip, drop) and smooth_ok(tr): best = tr
    return best


# 通り道に沿って足す方法: 投球らしい道すじをたくさん作り、その上の「ふだんとの違い」を足して、いちばん合計の大きいものを採る。
# 道すじは物理で作る: [投げ始め(秒), 球速(km/h), 遠近 r, 落ち方 b2, 打者での高さ, 手元での高さ](高さはマウンドと打者を結ぶ線から上へ。長さはマウンド〜打者を 1 とする)。
# 過去の球の形の統計で作ると、カメラの近さや向きが違う試合で取れなくなる
PATH_WIDE = ((62, .35), (145, .85), np.array([-.36, -.016, .068]), np.array([.108, .08, .025]))   # (球速と r の下限, 上限, 落ち方と高さのまんなか, ばらつき)
PATH_MIN = 8.0      # 合計の強さの下限。投げていない時刻では 99% が 5 未満
PATH_N, PATH_ITER = 150000, 8

def accumulate(F, mound, home, fps, shape=PATH_WIDE, seed=0):
    """返り値 (強さ, 線, 道すじの数字)。線が見つからなければ (強さ, [], …)"""
    T, H, W = F.shape; v = home - mound; L = np.linalg.norm(v)
    if L < 50 or T < 12: return 0.0, [], None
    u = v / L; n = np.array([u[1], -u[0]]); n = n if n[1] < 0 else -n
    q = np.array([mound, home]); x0, x1 = int(max(q[:, 0].min() - .12 * L, 0)), int(min(q[:, 0].max() + .12 * L, W)); y0, y1 = int(max(q[:, 1].min() - .28 * L, 0)), int(min(q[:, 1].max() + .18 * L, H))
    A = F[:, y0:y1, x0:x1].astype(np.float32); H, W = A.shape[1:]; m = mound - (x0, y0); med, hi = background(A)
    sg = np.maximum(1.4826 * np.median(np.abs(A[::2] - med), axis=0), 2.5) + .6 * np.maximum(hi - med, 0)
    E, D = np.zeros_like(A), np.zeros_like(A); k3 = np.ones((3, 3), np.uint8)
    for k in range(1, T - 1):
        a, b, c = A[k - 1], A[k], A[k + 1]
        up = np.minimum(b - np.maximum(a, med), b - np.maximum(c, med)); dn = np.minimum(np.minimum(a, med) - b, np.minimum(c, med) - b)   # 明るい地面の前では、ボールの陰の側が暗く写る
        e = np.clip(np.maximum(up, DARK * dn) / sg, -1, 6)
        big = cv2.blur(np.abs(b - med), (31, 31)) > 14; e[big] = np.minimum(e[big], .5)   # 人の動きの中は信用しない
        D[k] = e; E[k] = cv2.dilate(e, k3)
    G = np.arange(int(np.ceil(22 * fps / 30)))   # 約0.73秒ぶん
    def path(h, k):
        t = k / fps - h[:, :1]; T = MOUND_HOME_M * 3.6 / h[:, 1:2]; q = t / T; X = 1.053 * q - .053 * q * q   # 実際の距離の割合(本塁までに約1割減速)
        r = h[:, 2:3]; s = np.where(X > .05, r * X / np.maximum(1 - (1 - r) * X, .05), 9)
        b2, e, b0 = h[:, 3:4], h[:, 4:5], h[:, 5:6]; o = (b2 * t + (e - b0) / T - b2 * T) * t + b0
        return s, m[0] + L * (s * u[0] + o * n[0]), m[1] + L * (s * u[1] + o * n[1])
    def score(h):
        k = np.ceil(h[:, :1] * fps) + G; s, x, y = path(h, k)
        ok = (s < .95) & (k < T - 1) & (k > 0) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        e = np.where(ok, E[np.clip(k, 0, T - 1).astype(int), np.clip(y, 0, H - 1).astype(int), np.clip(x, 0, W - 1).astype(int)], 0)
        c = ok.sum(1); return np.where(c >= 8, e.sum(1) / np.sqrt(np.maximum(c, 1)), -9)
    rng = np.random.default_rng(seed); lo, hi, c, w = shape; lim = np.array([[-.1, 60, .3], [.65, 150, .95]])
    h = np.column_stack([rng.uniform(0, .6, PATH_N), rng.uniform(lo[0], hi[0], PATH_N), rng.uniform(lo[1], hi[1], PATH_N), rng.normal(c, w, (PATH_N, 3))]); sd = np.array([.12, 14, .3 * (hi[1] - lo[1]), *w])
    for i in range(PATH_ITER + 1):
        h[:, :3] = np.clip(h[:, :3], *lim); sc = np.concatenate([score(b) for b in np.array_split(h, 8)]); o = np.argsort(-sc)[:400]; top = h[o]
        if i < PATH_ITER: h = np.concatenate([top] + [top + rng.normal(size=top.shape) * sd * .35 * .6 ** i for _ in range(60)])
    best, par = float(sc[o[0]]), top[0].copy()
    if best < PATH_MIN: return best, [], par
    # 道すじの近くの、いちばん違いの大きい点に合わせ直し、なめらかな線からはずれた点を捨てる
    k = np.arange(max(int(np.ceil(top[0, 0] * fps)), 1), T - 1); s, px, py = (a[0] for a in path(top[:1], k[None])); on = (s < .97) & (px > 5) & (py > 5) & (px < W - 6) & (py < H - 6); k, px, py = k[on], px[on], py[on]
    for r in (5, 4, 3):
        P = []
        for kk, x, y in zip(k, px, py):
            xi, yi = int(round(x)), int(round(y)); a, b = max(yi - r, 0), max(xi - r, 0); w = cv2.blur(D[kk], (3, 3))[a:yi + r + 1, b:xi + r + 1]
            if not w.size or w.max() < 1.0: continue
            z = np.where(w > .5 * w.max(), w, 0); yy, xx = np.mgrid[a:a + w.shape[0], b:b + w.shape[1]]; P.append((kk, (z * xx).sum() / z.sum(), (z * yy).sum() / z.sum()))
        if len(P) < 8: return best, [], par
        P = np.array(P); keep = np.ones(len(P), bool); t = P[:, 0] - P[0, 0]
        for _ in range(4):
            cx, cy = (np.polyfit(t[keep], P[keep, i], 2 if keep.sum() < 10 else 3) for i in (1, 2)); e = np.hypot(np.polyval(cx, t) - P[:, 1], np.polyval(cy, t) - P[:, 2]); new = e < max(2.0, 2.5 * np.median(e[keep]))
            if new.sum() < 8 or (new == keep).all(): break
            keep = new
        px, py = np.polyval(cx, k - P[0, 0]), np.polyval(cy, k - P[0, 0])
    P = P[keep]
    while len(P) > 8 and P[2, 0] - P[0, 0] > 3: P = P[1:]      # 端のまばらな点は、手を離れる前や打者を過ぎたコマ
    while len(P) > 8 and P[-1, 0] - P[-3, 0] > 3: P = P[:-1]
    if len(P) < 8 or len(P) / (P[-1, 0] - P[0, 0] + 1) < .5: return best, [], par
    return best, [(int(a), float(b + x0), float(c + y0)) for a, b, c in P], par

DARK = 0.8   # 暗く写った側の重み


def along(F, m, home, fps, shape=PATH_WIDE):
    """通り道に沿って足す方法で取れた線(手を離れた近くから打者の近くまで追えたものだけ)→ (線, 強さ, 道すじの数字)"""
    s, tr, par = accumulate(F, m, home, fps, shape)
    if tr:
        a, b = progress(tr[:1], m, home)[0], progress(tr[-1:], m, home)[0]; k = speed(tr, m, home, fps, DEPTH)[0]
        if not (a <= PART_START and b >= PART_END and k and 60 <= k <= 165): tr = []
    return tr, s, par


def shape_of(pars):
    """取れた球の道すじの数字から、その動画の道すじの範囲を決める(固定したカメラなら遠近は同じ)。球速だけは広いまま"""
    Q = np.array(pars)[:, 1:]; c = np.median(Q, 0); w = np.maximum(1.48 * np.median(abs(Q - c), 0), [0, .03, .05, .04, .012])
    return ((62, max(c[1] - 2 * w[1], .3)), (145, min(c[1] + 2 * w[1], .95)), c[2:], w[2:] * 1.3)


def by_points(F, m, home, fps):
    """1コマごとに点を拾ってつなぐ方法 → (線, ゆるい条件で取れたか)"""
    H, W = F.shape[1:]
    LM = line_mask(F) > 0   # ラインの上の点は捨てる(ボールがラインに重なるコマは、つなぐときに飛ばす)
    off = lambda C: [[(x, y) for x, y in c if not LM[min(int(y), H - 1), min(int(x), W - 1)]] for c in C]
    # 地面の前を通る球は C1(ちらつく場所を捨てる)、木や建物の前を通る球は C2(場所ごとの揺れと比べる)が得意。
    # C2 はちらつきがもう除けているので、上から始まる線・画面の下へ落ちない線も認める。点の多い線を採る
    bg = background(F)
    C1 = quiet(off([[]] + [cands(F, k) for k in range(1, len(F) - 1)] + [[]]), (H, W))
    C2 = off([[]] + [cands_bg(F, k, bg) for k in range(1, len(F) - 1)] + [[]])
    for part in (False, True):
        tr = max(link2(C1, m, home, LM, part=part), link2(C2, m, home, LM, 0.25, None, part=part), key=len)
        if tr: return tr, part
    return [], False


def mounds_of(info):
    """動画の解析結果から、区間ごとのマウンド位置の列"""
    return info.get("mounds") or ([info["mound"]] if info.get("mound") else [])


def mound_index(ms, t):
    """時刻 t のマウンドの番号: t を含む区間のもの。どこにも入らなければ、いちばん近い区間のもの"""
    def gap(d):
        a, b = d.get("segment") or (0, 1e9)
        return 0 if a - 1 <= t <= b + 1 else min(abs(t - a), abs(t - b))
    return min(range(len(ms)), key=lambda i: gap(ms[i]))


def mound_at(ms, t):
    """時刻 t のマウンドの位置(mounds_of の1つ)"""
    return ms[mound_index(ms, t)]


# 遠近の補正: 画面上の進み s(マウンド=0、打者=1)を、実際の距離の割合 s / (r + (1 - r) s) に直す。打者のほうがカメラに近い(画面上で速く進む)ほど r は小さい。
# r は、ボールの速さが本塁までに約1割落ちる(空気抵抗)ように、構図ごとに決める。補正しないと、3割進んだ所から追えた球は約 15km/h 速く出る
DEPTH, SLOW = 0.6, 0.10   # 決められないときの値(手元の 60 イニングの中央値)と、本塁までの減速

def progress(tr, mound, home):
    v = home - mound; return (np.array([q[1:] for q in tr], float) - mound) @ v / (v @ v)


def depth_of(tracks, home, fps):
    """構図の遠近 r。tracks: [(線, マウンド)]。端まで追えた球が3球なければ DEPTH"""
    G = np.arange(.45, .86, .01); R = []
    for tr, m in tracks:
        s = progress(tr, m, home)
        if len(tr) < 9 or s[0] > START_MAX or s[-1] < 0.8: continue
        t = np.array([q[0] for q in tr], float); t = (t - t[0]) / fps; e = []
        for r in G:
            a, b, _ = np.polyfit(t, s / (r + (1 - r) * s), 2); e.append(abs(2 * a * t[-1] / b + SLOW) if b > 0 else 9)
        R.append(G[int(np.argmin(e))])
    return float(np.median(R)) if len(R) >= 3 else DEPTH


def speed(tr, mound, home, fps, r=DEPTH):
    """線 → (球速の目安か None, 始まりの位置, 終わりの位置)。位置はマウンド→打者の割合。遠近を補正した平均の速さ"""
    s = progress(tr, mound, home); x = s / (r + (1 - r) * s); dt = (tr[-1][0] - tr[0][0]) / fps
    return (round((x[-1] - x[0]) * MOUND_HOME_M / dt * 3.6) if dt > 0 else None), float(s[0]), float(s[-1])


ORDER = os.environ.get("PITCHCUT_TRACK", "path")   # path: 道すじ → AI / ai: AI → 道すじ / old: 道すじだけ


def side_homes(first, other, mound):
    """球ごとの打者の位置の候補(いちばん・反対側)→ (多い側の中央値, 反対側の中央値, 左右が割れているか)。
    左右が混ざったまま中央値を取ると、だれもいない真ん中になるので、マウンドの左右で分ける"""
    L = np.array([p[0] < mound[0] for p in first]); left = 2 * L.sum() >= len(L)
    a = np.array(first)[L == left]
    b = np.array([p for p in (*first, *other) if (p[0] < mound[0]) != left])
    return np.median(a, axis=0), np.median(b if len(b) else other, axis=0), 3 * (L != left).sum() >= len(L)


def track_pitches(video, times, rotate, mounds, log=None, known=(), ai=True, failed=None):
    """times: リリース時刻(秒)の列。mounds: 区間ごとのマウンド位置(mounds_of)。返り値: 各球について None か
    {'pts': [[秒, x, y], ...](x, y は回転後の画面に対する 0〜1), 'release': 秒, 'kmh': 球速の目安}。
    途中までしか追えていない線には 'part': True と 'span': [始まり, 終わり] が付き、追い始めが遅ければ release は None。
    known: 一部の球だけ取り直すときの、ほかの球で分かっている打者の位置と線 [(秒, [x, y], 線)](x, y は 0〜1。線はなくてもよい)
    failed: リストを渡すと、エラーで調べられなかった球の番号を入れる(線が見つからなかった球と区別するため)
    構図の遠近と道すじの範囲は mounds の 'path' に残し、一部だけ取り直すとき(known があるとき)に使う
    ai: False なら自前の AI を使わず、道すじだけで探す"""
    if not mounds: return [None] * len(times)
    size = probe(video)
    fps = size[2]
    pre, post = 0.3, 1.3
    k0 = int(round(pre * fps))
    def load(t): return stabilize(read_gray(video, t - pre, pre + post, rotate, size)[0])
    def crop(F, m, home):
        """マウンドと打者のあいだだけを切り出す。返り値 (コマ, 左上の位置)"""
        L = np.linalg.norm(home - m); H, W = F.shape[1:]
        x0, x1 = int(max(min(m[0], home[0]) - .2 * L, 0)), int(min(max(m[0], home[0]) + .2 * L, W))
        y0, y1 = int(max(min(m[1], home[1]) - .42 * L, 0)), int(min(max(m[1], home[1]) + .25 * L, H))
        return F[:, y0:y1, x0:x1].copy(), np.array([x0, y0], float)
    got = [None] * len(times)
    depth = {}
    import ballnet
    ai = ai and ORDER != "old"
    if ai and ballnet.net() is None:
        ai = False
        if log and ballnet.error(): log(f"    注意: ボールを探す AI を使えないので、これまでの方法だけで探します({ballnet.error()})")
    where = [mound_index(mounds, t) for t in times]
    for mi in sorted(set(where)):
        m = np.array([mounds[mi]["x"], mounds[mi]["y"]], float) * scale_of(*size[:2])
        D = {}
        for i in [i for i, w in enumerate(where) if w == mi]:
            try:
                F = load(times[i])
                if len(F) < 20: continue
                h = home_of(F, m, k0)
                D[i] = [F.shape, h, home_of(F, m, k0, h), crop(F, m, h)]
            except Exception as e:
                if failed is not None: failed.append(i)
                if log: log(f"    軌跡: {e}")
        if not D: continue
        hh, ww = next(iter(D.values()))[0][1:]
        ok = [np.array(q[1]) * (ww, hh) for q in known if mound_index(mounds, q[0]) == mi]
        prev = (mounds[mi].get("path") or {}) if ok else {}
        def attempt(home, fn, todo, at):
            """todo の球に fn(コマ, マウンド, 打者) を試す。コマは、切り出したときの位置 at が home から離れていれば読み直す"""
            R = {}
            for i in todo:
                try:
                    if np.linalg.norm(at(i) - home) > .08 * np.linalg.norm(home - m): D[i][3] = crop(load(times[i]), m, home); D[i][1] = home
                    C, o = D[i][3]; r = fn(C, m - o, home - o)
                    if r[0]: R[i] = ([(k, x + o[0], y + o[1]) for k, x, y in r[0]], *r[1:])
                except Exception as e:
                    if failed is not None: failed.append(i)
                    if log: log(f"    軌跡: {e}")
            return R
        memo = {}
        def net(C, a, b, part=False):
            """自前の AI で探した線。同じコマは1回だけ調べる。投球ではありえない速さの線は捨てる"""
            key = (id(C), *np.round([*a, *b], 1))
            if key not in memo:
                live = {id(d[3][0]) for d in D.values()}
                for q in [q for q in memo if q[0] not in live]: del memo[q]   # 読み直して使わなくなったコマは手放す
                memo[key] = (C, ballnet.find(C, a, b))   # C も持っておく(id が使い回されないように)
            tr = link2(memo[key][1], a, b, None, .25, None, part=part)
            k = speed(tr, a, b, fps)[0] if tr else None
            return (tr if k and 60 <= k <= 165 else [],)
        # 打者の位置は区間の中でほぼ同じなので、中央値を使う
        home, alt, split = side_homes([d[1] for d in D.values()], [d[2] for d in D.values()], m)
        if ok: home = np.median(ok, axis=0)
        unsure = lambda n: not ok and (split or n < .25 * len(D))   # 打者を反対側の人と間違えているかもしれない
        pos = lambda i: D[i][1]
        sh0 = tuple(np.array(x) if k > 1 else tuple(x) for k, x in enumerate(prev["shape"])) if prev.get("shape") else PATH_WIDE
        wide = lambda C, a, b: along(C, a, b, fps, sh0)
        full = {}
        if ai and ORDER == "ai":   # 先に自前の AI で探し、最後まで追えなかった球だけを道すじで探す
            full = attempt(home, net, D, pos)
            if unsure(len(full)):
                R2 = attempt(alt, net, D, pos)
                if len(R2) > len(full): full, home = R2, alt
        R = attempt(home, wide, [i for i in D if i not in full], pos)
        if unsure(len(R) + len(full)):
            R2 = attempt(alt, wide, D, pos)
            if len(R2) > len(R) + len(full): R, full, home = R2, {}, alt
        sure = [r[2] for r in R.values() if r[1] >= PATH_MIN + 1]; sh = None
        if len(sure) >= 3:   # 取れた球から遠近と落ち方の範囲を絞り、取れなかった球を探し直す
            sh = shape_of(sure); R.update(attempt(home, lambda C, a, b: along(C, a, b, fps, sh), [i for i in D if i not in R and i not in full], pos))
        R = {i: (r[0], False) for i, r in {**R, **full}.items()}
        short = lambda i: i not in R or not (progress(R[i][0][:1], m, home)[0] <= START_MAX and progress(R[i][0][-1:], m, home)[0] >= .8)
        if ai and ORDER == "path":   # 最後まで追えなかった球を、自前の AI で探し直す
            A = {i: (r[0], False) for i, r in attempt(home, net, [i for i in D if short(i)], pos).items()}
            if not ok and len({**R, **A}) < .25 * len(D):   # 道すじでは両側とも取れなかった: AI でも反対側を試す
                A2 = {i: (r[0], False) for i, r in attempt(alt, net, D, pos).items()}
                if len(A2) > len({**R, **A}): R, A, home = {}, A2, alt
            R.update(A)
        R.update(attempt(home, lambda C, a, b: by_points(C, a, b, fps), [i for i in D if i not in R], pos))
        if ai:   # それでも何も取れない球は、途中までの線でもよい
            R.update({i: (r[0], True) for i, r in attempt(home, lambda C, a, b: net(C, a, b, True), [i for i in D if i not in R], pos).items()})
        for i, (tr, part) in R.items(): got[i] = (times[i], D[i][0], home, mi, m, tr, part)
        if len(sure) >= 3: depth[mi] = float(np.median([q[2] for q in sure]))
        elif prev.get("depth"): depth[mi] = prev["depth"]
        else:   # 取り直しなら、ほかの球の線も使って決める
            old = [[(t * fps, x * ww, y * hh) for t, x, y in q[2]["pts"]] for q in known if len(q) > 2 and q[2] and mound_index(mounds, q[0]) == mi]
            depth[mi] = depth_of([(tr, m) for tr in [r[0] for r in R.values()] + old], home, fps)
        if not ok: mounds[mi]["path"] = {"depth": round(depth[mi], 3), **({"shape": [np.round(x, 4).tolist() for x in sh]} if sh else {})}
    out = []
    for g in got:
        if not g: out.append(None); continue
        t, shape, home, mi, m, tr, part = g
        H, W = shape[1], shape[2]; t0 = max(t - pre, 0)
        pts = [[round(t0 + k / fps, 3), round(x / W, 4), round(y / H, 4)] for k, x, y in tr]
        kmh, s0, s1 = speed(tr, m, home, fps, depth[mi])
        if not (kmh and 60 <= kmh <= 165):   # 投球ではありえない速さ: 別のものを拾っている
            out.append(None); continue
        late = s0 > START_MAX
        x = {"pts": pts, "release": None if late else round(pts[0][0] - 1 / fps, 2), "kmh": kmh,
             "home": [round(float(home[0] / W), 4), round(float(home[1] / H), 4)]}
        if late or s1 < 0.8: x.update(part=True, span=[round(s0, 2), round(s1, 2)])
        out.append(x)
    return out


# ---------- コースの高さ: ボールがホームに来たときの打者の体を物差しにする ----------
def read_bgr(video, t, rotate=None, size=None):
    w, h, _ = size or probe(video)
    if rotate in ("ccw", "cw"): w, h = h, w
    vf = {"ccw": "transpose=2", "cw": "transpose=1"}.get(rotate or "", "null")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", video, "-frames:v", "1", "-vf", vf,
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, creationflags=NOWIN)
    a = np.frombuffer(r.stdout, np.uint8)
    return a[:w * h * 3].reshape(h, w, 3).copy() if len(a) >= w * h * 3 else None


def batter_body(video, track, rotate, body, size=None):
    """ボールが打者の所に来たコマで打者の膝・腰・肩の高さを取り、球の高さを打者の体に対する割合で返す。
    返り値 {"z": 膝=0・(肩と腰の中間)=1 の高さ, "t": 秒} か None"""
    pts = np.array(track["pts"], float)
    if len(pts) < 5 or track.get("span", [0, 1])[1] < ZONE_END: return None
    size = size or probe(video)
    W, H = (size[1], size[0]) if rotate in ("ccw", "cw") else (size[0], size[1])
    hx, hy = track["home"][0] * W, track["home"][1] * H
    x, y, t = pts[:, 1] * W, pts[:, 2] * H, pts[:, 0]
    # 打者の位置までの残りを、最後の数コマの速さで延ばす
    vx = (x[-1] - x[-4]) / max(t[-1] - t[-4], 1e-3)
    dt = 0.0 if abs(vx) < 1 else float(np.clip((hx - x[-1]) / vx, 0, 0.25))
    ta = t[-1] + dt
    img = read_bgr(video, ta, rotate, size)
    if img is None: return None
    # 打者のまわりだけを推定する
    cw, ch = int(0.30 * W), int(0.55 * H)
    x0, y0 = int(np.clip(hx - cw / 2, 0, W - cw)), int(np.clip(hy - ch * 0.55, 0, H - ch))
    kp, sc = body(np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw]))
    best, bh = None, 0
    for k, s in zip(kp, sc):
        if min(s[[5, 6, 11, 12, 13, 14]]) < 0.3: continue
        k = k + [x0, y0]
        hip = k[[11, 12]].mean(0)
        if abs(hip[0] - hx) > 0.12 * W: continue
        tall = k[[15, 16]][:, 1].mean() - k[[5, 6]][:, 1].mean()   # 立っている人(打者)ほど大きい。捕手はしゃがむ
        if tall > bh: best, bh = k, tall
    if best is None: return None
    sh, hip, knee = best[[5, 6]][:, 1].mean(), best[[11, 12]][:, 1].mean(), best[[13, 14]][:, 1].mean()
    top = (sh + hip) / 2
    if knee - top < 10: return None
    # ボールが打者の腰の位置(横)に来たときの高さ: 軌跡を2次で延ばす
    bx = best[[11, 12]][:, 0].mean()
    c = np.polyfit(x, y, 2)
    yb = float(np.polyval(c, bx)) if min(x) - 0.3 * W < bx < max(x) + 0.3 * W else float(y[-1])
    return {"z": round((knee - yb) / (knee - top), 3), "t": round(ta, 3),
            "knee": round(knee / H, 4), "top": round(top / H, 4)}
