"""投球動作の数字を1球ごとに出す。リリース前後だけを元のコマ数(30/60fps)で読み、マウンドの投手に骨格推定をかける。
出す数字(体の大きさで割った値なので、撮影距離が違っても比べられる):
  足上げ   … 上げた膝の高さ(腰=0、肩と腰の中間までの長さ=1)
  踏み出し … 着地したときの両足首の間の長さ(立ったときの 鼻〜足首 の長さ=1)
  腕の角度 … リリースのとき、肩→手首 が水平から何度上か(ホーム方向を0°、真上を90°)
  腕       … トップ(手がいちばん高いとき)とリリースの手の高さ(立ったときの高さ=1)、
             リリースの腕の角度(肩→手首がホーム方向の水平から何度上か)、着地とトップでの肘の高さ(肩より上なら +、胴の長さ=1)
  リリース … 軸足からの前への出(立ったときの高さ=1)
  上体     … リリースのとき、腰→肩 が真上からホーム方向へ何度倒れているか
  間合い   … 足を上げたまま止めている秒数、下ろし始め→着地、着地→リリースの秒数
"""
import subprocess
import numpy as np
import balltrack

NOWIN = balltrack.NOWIN
NOSE, LSH, RSH, LWR, RWR, LHIP, RHIP, LKNE, RKNE, LANK, RANK = 0, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16
UP = 3.0           # 切り出した投手のまわりを何倍に拡大して骨格推定するか


def read_crop(video, t0, dur, rotate, box, size, up=UP):
    """回転後の画面の box=(x0, y0, w, h) を、元のコマ数で切り出して up 倍に拡大した BGR のコマ列"""
    x0, y0, w, h = box
    W, H = int(w * up) // 2 * 2, int(h * up) // 2 * 2
    vf = {"ccw": "transpose=2,", "cw": "transpose=1,"}.get(rotate or "", "")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t0, 0):.3f}", "-i", video, "-t", f"{dur:.3f}", "-an",
                        "-vf", f"{vf}crop={w}:{h}:{x0}:{y0},scale={W}:{H}:flags=bicubic",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, creationflags=NOWIN)
    a = np.frombuffer(r.stdout, np.uint8)
    n = len(a) // (W * H * 3)
    return a[:n * W * H * 3].reshape(n, H, W, 3)


def pick(kps, scs, prev, mx, my, torso):
    """コマの中の人物から投手を選ぶ(前のコマの腰に近い人、最初はマウンドの位置に近い人)"""
    best, bd = None, 1e9
    for k, s in zip(kps, scs):
        if np.median(s[[LSH, RSH, LHIP, RHIP, LKNE, RKNE, LANK, RANK]]) < 0.3: continue
        hip = k[[LHIP, RHIP]].mean(0)
        ref = prev if prev is not None else np.array([mx, my - 1.8 * torso])
        d = np.hypot(*(hip - ref)) / torso
        if d < bd: best, bd = (k, s), d
    return best if best is not None and bd < (1.5 if prev is not None else 3.0) else None


def smooth(a, k=3):
    """コマごとの値のぶれを中央値でならす(NaN は前後で埋める)"""
    a = np.array(a, float)
    for j in range(a.shape[1]):
        v = a[:, j]; ok = ~np.isnan(v)
        if ok.sum() >= 2: a[:, j] = np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok])
    out = a.copy()
    for i in range(len(a)):
        out[i] = np.median(a[max(0, i - k // 2):i + k // 2 + 1], 0)
    return out


def measure(video, rotate, mound, release, home_x, body, size=None, exact=True, arm_hint=None, debug=False, keep=False):
    """1球ぶんの投球動作の数字。release はリリースの時刻。ボールの軌跡から取れた時刻なら exact=True、
    検出の時刻(±0.5秒)なら exact=False。取れなければ None。keep なら、映像に重ねる骨格を "_pose" に付ける"""
    size = size or balltrack.probe(video)
    W, H = (size[1], size[0]) if rotate in ("ccw", "cw") else (size[0], size[1])
    fps = size[2]
    mx, my, torso = mound["x"], mound["y"], mound["torso"]
    d = 1.0 if home_x >= mx else -1.0                     # ホームの向き(画面の右なら +1)
    bw, bh = int(10 * torso), int(9 * torso)
    x0 = int(np.clip(mx - bw / 2 + d * 1.5 * torso, 0, W - bw)); y0 = int(np.clip(my - 7 * torso, 0, H - bh))
    t0 = max(0.0, release - (1.6 if exact else 2.1))   # 動画の冒頭近くの球でも、コマの時刻がずれないように
    up = min(UP, 720.0 / bw)   # 投手が大きく写っている動画では拡大を控える(メモリを使いすぎないように)
    frames = read_crop(video, t0, 2.0 if exact else 3.0, rotate, (x0, y0, bw, bh), size, up)
    if len(frames) < 20: return None
    ts = t0 + np.arange(len(frames)) / fps
    seq, prev = [], None
    for fr in frames:
        kp, sc = body(fr)
        kp = np.asarray(kp, np.float32).reshape(-1, 17, 2) / up + [x0, y0]; sc = np.asarray(sc, np.float32).reshape(-1, 17)
        p = pick(kp, sc, prev, mx, my, torso)
        if p is None:
            seq.append(np.full((17, 3), np.nan)); continue
        k, s = p
        prev = k[[LHIP, RHIP]].mean(0)
        seq.append(np.c_[k, s])
    seq = np.array(seq)
    if np.isnan(seq[:, 0, 0]).mean() > 0.3: return None
    xy = smooth(seq[:, :, :2].reshape(len(seq), -1)).reshape(len(seq), 17, 2)
    sc = np.nan_to_num(seq[:, :, 2])
    hip = xy[:, [LHIP, RHIP]].mean(1); sh = xy[:, [LSH, RSH]].mean(1)
    tl = np.median(np.hypot(*(sh - hip).T))                                         # 胴の長さ
    gy = np.median(np.max(xy[:, [LANK, RANK], 1], 1)[:10])                          # 地面(最初の構えの足首)
    stand = np.median(gy - xy[:10, NOSE, 1])                                         # 立ったときの 鼻〜足首
    if not (2.0 * tl < stand < 5.5 * tl): return None
    if exact:
        ir0 = int(np.argmin(abs(ts - release)))
    else:   # 投げる手首(分からなければ両手首の速い方)がいちばん速いコマ(足上げを探せるよう、最初の0.8秒は除く)
        ws = {"L": (LWR,), "R": (RWR,)}.get(arm_hint, (LWR, RWR))
        v = np.max([np.hypot(*np.diff(xy[:, w], axis=0).T) for w in ws], 0)
        a0 = int(0.8 * fps)
        if len(v) <= a0 + 2: return None
        ir0 = a0 + int(np.argmax(v[a0:])) + 1
        release = float(ts[ir0])
    # 投げる腕: リリース前後で手首がいちばん速く動いた方
    sp = [np.nanmax(np.hypot(*np.diff(xy[max(0, ir0 - 8):ir0 + 6, w], axis=0).T)) for w in (LWR, RWR)]
    arm = {"L": (LSH, LWR), "R": (RSH, RWR)}.get(arm_hint) or ((LSH, LWR) if sp[0] > sp[1] else (RSH, RWR))
    # 足上げ: リリース前1.4秒の間で、膝がいちばん高くなったとき
    kneey = np.min(xy[:, [LKNE, RKNE], 1], 1)
    lo = max(0, ir0 - int(1.4 * fps))
    lifts = (hip[:, 1] - kneey) / tl
    il = lo + int(np.argmax(lifts[lo:ir0]))
    lift = lifts[il]
    # 足を上げたまま止めている間(頂点から 0.1 以内)。下ろし始めはその終わり
    a_, b_ = il, il
    while a_ > lo and lifts[a_ - 1] >= lift - 0.1: a_ -= 1
    while b_ < ir0 - 1 and lifts[b_ + 1] >= lift - 0.1: b_ += 1
    # 着地: 足上げのあと、両足首の前後の幅が最大の 90% に届いたとき
    gap = np.abs(xy[:, LANK, 0] - xy[:, RANK, 0])
    seg = gap[il:ir0 + 3]
    if len(seg) < 3: return None
    ip = il + int(np.argmax(seg >= 0.9 * seg.max()))
    stride = seg.max() / stand
    # 腕のトップ: 着地からリリースまでで、投げる手首がいちばん高いコマ
    hi = ip + int(np.argmin(xy[ip:ir0 + 3, arm[1], 1]))
    # リリース: トップのあと、手首がいちばん速くホームへ振られるコマ
    vx = d * np.diff(xy[:, arm[1], 0]); vy = np.diff(xy[:, arm[1], 1])
    j = slice(hi, min(len(vx), hi + int(0.2 * fps) + 1))
    ir = hi + int(np.argmax(np.hypot(vx[j], vy[j]))) + 1 if hi < len(vx) else hi
    ir = min(ir, len(xy) - 1)
    back = xy[ip, [LANK, RANK], 0][int(np.argmin(d * xy[ip, [LANK, RANK], 0]))]       # 軸足(後ろの足)の位置
    s_, w_ = xy[hi, arm[0]], xy[hi, arm[1]]
    slot = float(np.degrees(np.arctan2(s_[1] - w_[1], d * (w_[0] - s_[0]))))
    top_h = (gy - w_[1]) / stand
    ext = d * (xy[ir, arm[1], 0] - back) / stand
    # リリースのときの手の高さと腕の角度(肩→手首が、ホーム方向の水平から何度上か)、肘の高さ(肩より上なら +)
    el = LSH + 2 if arm[0] == LSH else RSH + 2          # 肘(左 7・右 8)
    rel_h = (gy - xy[ir, arm[1], 1]) / stand
    rv = xy[ir, arm[1]] - xy[ir, arm[0]]
    rel_ang = float(np.degrees(np.arctan2(-rv[1], d * rv[0])))
    elb_p = (xy[ip, arm[0], 1] - xy[ip, el, 1]) / tl
    elb_t = (xy[hi, arm[0], 1] - xy[hi, el, 1]) / tl
    tv = sh[ir] - hip[ir]
    tilt = float(np.degrees(np.arctan2(d * tv[0], -tv[1])))
    out = dict(lift=round(float(lift), 2), stride=round(float(stride), 2), slot=round(slot), top_h=round(float(top_h), 2), rel_h=round(float(rel_h), 2), rel_ang=round(rel_ang),
               elb_p=round(float(elb_p), 2), elb_t=round(float(elb_t), 2),
               ext=round(float(ext), 2), tilt=round(tilt), t_hold=round(float(ts[b_] - ts[a_]), 2), t_lift=round(float(ts[ip] - ts[b_]), 2),
               t_plant=round(float(ts[ir] - ts[ip]), 2), d_rel=round(float(ts[ir] - release), 2), arm="L" if arm[1] == LWR else "R",
               conf=round(float(np.mean(sc[[il, ip, hi]][:, [arm[0], arm[1], LANK, RANK, LKNE, RKNE]])), 2))
    if keep:
        import poses
        out["_pose"] = poses.pack(ts, xy, sc, W, H, il, ip, hi, ir, release if exact else ts[ir], out["arm"], d, gy, stand, back)
    if debug:
        out["_dbg"] = dict(ts=ts, xy=xy, il=il, ip=ip, ir=ir, box=(x0, y0, bw, bh), frames=frames, arm=arm, hi=hi)
    return out


def make_body(device="auto"):
    """骨格推定のモデル(使えれば GPU)"""
    import onnxruntime, rtmlib.tools.base as rb
    from rtmlib import Body
    import pitchcut
    rb.RTMLIB_SETTINGS["onnxruntime"]["dml"] = "DmlExecutionProvider"
    onnxruntime.set_default_logger_severity(3)
    if device == "auto":
        device = "dml" if "DmlExecutionProvider" in onnxruntime.get_available_providers() else "cpu"
    det, pose = pitchcut.model_paths()
    def mk(d):
        b = Body(det=det, det_input_size=(416, 416), pose=pose, pose_input_size=(192, 256),
                 mode="lightweight", backend="onnxruntime", device=d)
        b(np.zeros((256, 256, 3), np.uint8))   # GPU で実際に動くかを1回試す
        return b
    try:
        return mk(device)
    except Exception:
        if device == "cpu":
            raise
        return mk("cpu")   # GPU で動かせなければ CPU で


def measure_pitch(video, info, p, body, size, W, arm_hint=None, keep=False):
    """結果の1球(p)について。マウンドは区間ごとの位置から選ぶ"""
    tr = p.get("track") or {}
    ms = balltrack.mounds_of(info)
    if not ms: return None
    t = tr.get("release") or p["t"]
    m = balltrack.mound_at(ms, t)
    hx = (tr.get("home") or [None])[0]
    hx = hx * W if hx is not None else (W * 0.87 if m["x"] < W / 2 else W * 0.13)
    return measure(video, info.get("rotate"), m, t, hx, body, size, exact=bool(tr.get("release")), arm_hint=arm_hint, keep=keep)
