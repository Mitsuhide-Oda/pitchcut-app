"""投球の軌跡を動画から取る。カメラは固定(手ぶれは補正)なので、3コマ差分で動く小さな明るい点を拾い、
マウンドからホームへ向かう点列をつなぐ。結果は確認画面で動画に重ねて描くのと、リリース時刻・球速の目安に使う。"""
import json, subprocess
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


def read_gray(video, t0, dur, rotate=None, size=None):
    w, h, fps = size or probe(video)
    if rotate in ("ccw", "cw"): w, h = h, w
    W, H = int(w * SC) // 2 * 2, int(h * SC) // 2 * 2
    vf = {"ccw": "transpose=2,", "cw": "transpose=1,"}.get(rotate or "", "")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t0, 0):.3f}", "-i", video, "-t", f"{dur:.3f}",
                        "-vf", f"{vf}scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, creationflags=NOWIN)
    a = np.frombuffer(r.stdout, np.uint8)
    n = len(a) // (W * H)
    return a[:n * W * H].reshape(n, H, W), fps


def stabilize(F):
    out, acc = [F[0]], np.zeros(2)
    small = [cv2.resize(f, None, fx=0.25, fy=0.25).astype(np.float32) for f in F]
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


def home_of(F, mound, k0):
    """打者のいる場所: 投球後(スイング)の動きが集まる所。マウンドのまわりと奥は除く"""
    e = np.zeros(F.shape[1:], np.float32)
    for k in range(k0 + 8, min(k0 + 34, len(F) - 1)):
        e += cv2.absdiff(F[k], F[k - 1]).astype(np.float32)
    e = cv2.GaussianBlur(e, (0, 0), 25)
    H, W = e.shape
    yy, xx = np.mgrid[0:H, 0:W]
    e[np.hypot(xx - mound[0], yy - mound[1]) < 0.12 * W] = 0
    e[: max(int(mound[1] - 0.05 * H), 0)] = 0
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


def speed(tr, mound, home, fps):
    """線 → (球速の目安か None, 始まりの位置, 終わりの位置)。位置はマウンド→打者の割合。
    途中で途切れた線は、放物線で打者の近くまで延ばしてから測る(そのまま測ると遠近のせいで 6〜14km/h 遅く出る。延ばせば 2〜3km/h)。
    追い始めが遅い線は、延ばしても 17km/h 前後ずれることがあるので球速を出さない"""
    v = home - mound; L2 = v @ v
    k = np.array([q[0] for q in tr], float); s = (np.array([q[1:] for q in tr], float) - mound) @ v / L2
    s0, s1 = float(s[0]), float(s[-1])
    if s0 > START_MAX or k[-1] <= k[0]: return None, s0, s1
    end, ke = s1, k[-1]
    if s1 < 0.8:
        c = np.polyfit(k - k[0], s, 2); g = np.arange(k[-1] - k[0], k[-1] - k[0] + fps * 0.6, 0.02); hit = np.nonzero(np.polyval(c, g) >= 0.95)[0]
        if not len(hit): return None, s0, s1
        end, ke = 0.95, k[0] + g[hit[0]]
    return round((end - s0) * MOUND_HOME_M / ((ke - k[0]) / fps) * 3.6), s0, s1


def track_pitches(video, times, rotate, mounds, log=None, known=()):
    """times: リリース時刻(秒)の列。mounds: 区間ごとのマウンド位置(mounds_of)。返り値: 各球について None か
    {'pts': [[秒, x, y], ...](x, y は回転後の画面に対する 0〜1), 'release': 秒, 'kmh': 球速の目安}。
    途中までしか追えていない線には 'part': True と 'span': [始まり, 終わり] が付き、追い始めが遅ければ release と kmh は None。
    known: 一部の球だけ取り直すときの、ほかの球で分かっている打者の位置 [(秒, [x, y])](x, y は 0〜1)"""
    if not mounds: return [None] * len(times)
    size = probe(video)
    fps = size[2]
    pre, post = 0.3, 1.3
    data = []
    for t in times:
        mi = mound_index(mounds, t)
        m = np.array([mounds[mi]["x"], mounds[mi]["y"]], float) * SC
        try:
            F, fps = read_gray(video, t - pre, pre + post, rotate, size)
            if len(F) < 20: data.append(None); continue
            F = stabilize(F)
            k0 = int(round(pre * fps))
            home = home_of(F, m, k0)
            C = [[]] + [cands(F, k) for k in range(1, len(F) - 1)] + [[]]
            LM = line_mask(F) > 0   # ラインの上の点は捨てる(ボールがラインに重なるコマは、つなぐときに飛ばす)
            off = lambda C: [[(x, y) for x, y in c if not LM[min(int(y), LM.shape[0] - 1), min(int(x), LM.shape[1] - 1)]] for c in C]
            bg = background(F)
            C2 = [[]] + [cands_bg(F, k, bg) for k in range(1, len(F) - 1)] + [[]]
            data.append((t, F.shape, home, (off(C), off(C2)), mi, m, LM))
        except Exception as e:
            if log: log(f"    軌跡: {e}")
            data.append(None)
    # 打者の位置は区間ごとにほぼ同じなので、外れたものは中央値で置き換える
    hmed = {}
    for mi in {d[4] for d in data if d}:
        hh, ww = next(d[1] for d in data if d)[1:]
        ok = [np.array(h) * (ww, hh) for t, h in known if mound_index(mounds, t) == mi]
        hmed[mi] = np.median(ok or [d[2] for d in data if d and d[4] == mi], axis=0)
    out = []
    for d in data:
        if not d: out.append(None); continue
        t, shape, home, C, mi, m, LM = d
        H, W = shape[1], shape[2]
        if np.linalg.norm(home - hmed[mi]) > 0.15 * W: home = hmed[mi]
        # 地面の前を通る球は C1(ちらつく場所を捨てる)、木や建物の前を通る球は C2(場所ごとの揺れと比べる)が得意。
        # C2 はちらつきがもう除けているので、上から始まる線・画面の下へ落ちない線も認める。点の多い線を採る
        C1, C2 = quiet(C[0], (H, W)), C[1]
        # (2つの点を合わせて1回で探す方法も試したが、3球しか増えず、うち2球は 149・157km/h だったので入れていない)
        tr = max(link2(C1, m, home, LM), link2(C2, m, home, LM, 0.25, None), key=len)
        part = not tr
        if part: tr = max(link2(C1, m, home, LM, part=True), link2(C2, m, home, LM, 0.25, None, part=True), key=len)
        if not tr: out.append(None); continue
        t0 = max(t - pre, 0)
        pts = [[round(t0 + k / fps, 3), round(x / W, 4), round(y / H, 4)] for k, x, y in tr]
        kmh, s0, s1 = speed(tr, m, home, fps)
        late = s0 > START_MAX
        if not late and not (kmh and 60 <= kmh <= 165):   # 投球ではありえない速さ: 別のものを拾っている
            out.append(None); continue
        x = {"pts": pts, "release": None if late else round(pts[0][0] - 1 / fps, 2), "kmh": kmh,
             "home": [round(float(home[0] / W), 4), round(float(home[1] / H), 4)]}
        if part and (late or s1 < 0.8): x.update(part=True, span=[round(s0, 2), round(s1, 2)])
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
