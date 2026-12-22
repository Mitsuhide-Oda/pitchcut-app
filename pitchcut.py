#!/usr/bin/env python3
"""pitchcut: 試合動画(1イニング分)から投球の瞬間を検出する。

検出方式(--mode):
  pose      (既定) 骨格推定で投手の「足上げ→踏み出し」を探す。マウンド位置を自動で決め、その周辺だけ推定する
  pose-full 骨格推定を毎フレーム全画面で行う(遅いが、カメラが大きく動く動画でも追える)
  audio     捕球音だけで探す(速いが誤検出が多い。目安用)

--expected で記録上の球数を渡すと、検出数と比べて一致・不一致を出す。

使い方:
  python pitchcut.py 動画.mov --date 2026/03/06 --inning 1回裏
  python pitchcut.py 2回_1.MOV 2回_2.MOV --date 2026/03/06 --inning 2回表 --expected 18
オプションは --help を参照。
"""
import argparse, csv, html, json, os, re, subprocess, sys, tempfile, time
import numpy as np

NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # 解析は窓なしで動くので、子の ffmpeg が黒い窓を開かないように

SR = 16000
FPS = 5                       # 骨格推定の間隔(1秒あたり)
KEY = [5, 6, 11, 12, 13, 14, 15, 16]   # COCO17: 肩・腰・膝・足首


def log(*a):
    print(*a, flush=True)


DET_MODEL = "yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx"
POSE_MODEL = "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.onnx"


def model_paths():
    """同梱のモデルがあればそれを、なければ rtmlib に初回ダウンロードさせる(None)"""
    base = os.environ.get("PITCHCUT_MODELS") or os.path.join(
        getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))), "models")
    det, pose = os.path.join(base, DET_MODEL), os.path.join(base, POSE_MODEL)
    return (det, pose) if os.path.exists(det) and os.path.exists(pose) else (None, None)


# ---------- 音声 ----------
def load_audio(video):
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "a.raw")
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(SR),
                            "-f", "s16le", wav], capture_output=True, creationflags=NOWIN)
        if r.returncode != 0 or not os.path.exists(wav) or os.path.getsize(wav) == 0:
            return None
        return np.fromfile(wav, dtype=np.int16).astype(np.float32) / 32768.0


def catch_candidates(x, th=21.0, gap=3.0, hp=4000.0):
    """捕球音らしい鋭い高域ピーク(秒, 突出dB)。4kHz以上の包絡が局所背景(前後2秒の中央値)から th dB 以上突出し、
    15ms で立ち上がるもの。投手への返球やバットの音も拾うので、単独では投球数の目安にしかならない。"""
    from scipy.signal import butter, sosfiltfilt, find_peaks
    from scipy.ndimage import median_filter
    y = sosfiltfilt(butter(4, hp, "highpass", fs=SR, output="sos"), x)
    hop = int(SR * 0.005); n = len(y) // hop
    db = 20 * np.log10(np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12))
    ex = db - median_filter(db, size=int(2.0 / 0.005), mode="nearest")
    rise = db - np.concatenate([np.full(3, db[0]), db[:-3]])
    s = ex * (rise > 4)
    p, _ = find_peaks(s, height=th, distance=int(gap / 0.005))
    return [(round(i * 0.005, 2), round(float(s[i]), 1)) for i in p]


# ---------- 骨格 ----------
def _ffmpeg_frames(video, fps, w, h, t0=0.0, t1=None):
    """ffmpeg で fps 枚/秒の BGR フレームを (t, frame) で返す。t0〜t1 秒だけにもできる。
    GPU デコード(d3d11va)を試し、だめなら CPU デコード。"""
    rng = (["-ss", f"{t0:.3f}"] if t0 else []) + (["-to", f"{t1:.3f}"] if t1 else [])
    done = 0   # ハードウェアで読めたコマ数(途中で失敗したら、その続きから CPU で読む)
    for hw in (["-hwaccel", "d3d11va"], []):
        p = subprocess.Popen(["ffmpeg", "-v", "error", *hw, *rng, "-i", video, "-an", "-vf", f"fps={fps}",
                              "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NOWIN)
        n, k = w * h * 3, 0
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            if k >= done:
                yield t0 + k / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            k += 1
        p.stdout.close(); p.wait()
        if p.returncode == 0 and k:
            return
        done = max(done, k)


def pose_frames(video, body, crop=None, windows=None, fps=FPS, label=""):
    """動画を fps 間隔で骨格推定。crop=(x0,y0,w,h) ならその範囲だけ。windows=[(t0,t1),...] ならその区間だけ。
    返り値: [(t, kp[N,17,2], sc[N,17])](座標は全画面基準)"""
    import cv2
    rot = rotation(video)
    cap = cv2.VideoCapture(video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    nfr = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    step = max(1, round(vfps / fps))
    out, i, t0 = [], 0, time.time()
    wins = sorted(windows) if windows else None
    wi = 0
    if wins is None or (len(wins) == 1 and wins[0][1] - wins[0][0] > 20):
        # 全編(または長い1区間)を通すときは ffmpeg(GPU デコード)で fps 枚/秒だけ取り出す方が
        # cv2 で全フレームを展開するより速い
        W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        rng = (wins[0][0], wins[0][1]) if wins else (0.0, None)
        for t, fr in _ffmpeg_frames(video, fps, W0, H0, *rng):
            fr = _apply_rot(fr, rot)
            if crop:
                x0, y0, w, h = crop
                fr = fr[y0:y0 + h, x0:x0 + w]
            kp, sc = body(fr)
            kp = np.asarray(kp, np.float32).reshape(-1, 17, 2); sc = np.asarray(sc, np.float32).reshape(-1, 17)
            if crop:
                kp = kp + np.array([crop[0], crop[1]], np.float32)
            out.append((t, kp, sc))
            if len(out) % 250 == 0 and nfr:
                el = time.time() - t0
                log(f"    {label}骨格推定 {t:.0f}/{nfr / vfps:.0f}秒  (経過 {el:.0f}秒, 残り約 {el / max(t, 1) * (nfr / vfps - t):.0f}秒)")
        if out:
            return out
        log("    ffmpeg で読めなかったので OpenCV で読み直します")
        cap = cv2.VideoCapture(video)
    while True:
        t = i / vfps
        if wins is not None:
            while wi < len(wins) and t > wins[wi][1]:
                wi += 1
            if wi >= len(wins):
                break
            if t < wins[wi][0] - 1.0 / vfps:
                # 区間の手前まで飛ばす(2秒以上先ならシーク)
                if wins[wi][0] - t > 2.0:
                    i = int(wins[wi][0] * vfps) // step * step
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    continue
        if not cap.grab():
            break
        if i % step == 0 and (wins is None or wins[wi][0] <= t <= wins[wi][1]):
            ok, fr = cap.retrieve()
            if ok:
                fr = _apply_rot(fr, rot)
                if crop:
                    x0, y0, w, h = crop
                    fr = fr[y0:y0 + h, x0:x0 + w]
                kp, sc = body(fr)
                kp = np.asarray(kp, np.float32).reshape(-1, 17, 2); sc = np.asarray(sc, np.float32).reshape(-1, 17)
                if crop:
                    kp = kp + np.array([crop[0], crop[1]], np.float32)
                out.append((t, kp, sc))
                if len(out) % 250 == 0 and wins is None and nfr:
                    el = time.time() - t0
                    log(f"    {label}骨格推定 {t:.0f}/{nfr / vfps:.0f}秒  (経過 {el:.0f}秒, 残り約 {el / max(t, 1) * (nfr / vfps - t):.0f}秒)")
        i += 1
    cap.release()
    return out


def feats(p, s, min_sc=0.3):
    if min(s[KEY]) < min_sc:
        return None
    hip = p[[11, 12]].mean(0); sh = p[[5, 6]].mean(0)
    torso = float(np.linalg.norm(hip - sh)) + 1e-6
    lift = (hip[1] - min(p[13][1], p[14][1])) / torso      # 膝が腰に近いほど大(直立で約-0.9、足上げで> -0.35)
    stride = abs(p[15][0] - p[16][0]) / torso              # 両足首の横幅
    return dict(x=float(hip[0]), hipy=float(hip[1]), y=float(max(p[15][1], p[16][1])), torso=torso,
                lift=float(lift), stride=float(stride))


def tracks(frames, max_jump=1.0, keep_lost=0.61):
    """人物をフレーム間で最近傍(腰の位置)により連結する。"""
    trs, active = [], []
    for t, kp, sc in frames:
        fs = [f for f in (feats(p, s) for p, s in zip(kp, sc)) if f]
        used, new_active = set(), []
        for tr in active:
            lt, lf = tr[-1]
            if t - lt > keep_lost:
                continue
            best, bd = None, 1e9
            for i, f in enumerate(fs):
                if i in used: continue
                d = np.hypot(f["x"] - lf["x"], f["hipy"] - lf["hipy"]) / lf["torso"]
                if d < bd: best, bd = i, d
            if best is not None and bd < max_jump * (1 + 2 * (t - lt)):
                tr.append((t, fs[best])); used.add(best)
            new_active.append(tr)
        for i, f in enumerate(fs):
            if i not in used:
                tr = [(t, f)]; trs.append(tr); new_active.append(tr)
        active = new_active
    return trs


def motion_events(trs, lift_th=-0.35, stride_th=1.4, rest_lift=-0.5, max_gap=1.2, move_th=0.6, drop_th=0.4):
    """「足上げ → 踏み出し」の動作。時刻は踏み出し(≒リリース直前)。
    既定値は、手元の試合動画数本で検出数が記録と合うように決めたもの。"""
    ev = []
    for tr in trs:
        i = 0
        while i < len(tr):
            t, f = tr[i]
            if f["lift"] > lift_th:
                before = [g["lift"] for tt, g in tr if t - 1.6 <= tt < t]
                if not before or min(before) < rest_lift:     # 直前は直立/セット(捕手のしゃがみ等の持続を除外)
                    t_end = t                                  # 足上げを保つ投手のため、足を下ろすまで待つ
                    for tt, g in tr:
                        if tt <= t: continue
                        if tt - t_end > 0.45 or g["lift"] < lift_th - 0.2: break
                        t_end = tt
                    after = [(tt, g) for tt, g in tr if t < tt <= t_end + max_gap]

                    def strided(g):   # 両足首の幅が広い、または腰がホーム方向へ移動しつつ沈む
                        if g["stride"] > stride_th: return True
                        return (abs(g["x"] - f["x"]) / f["torso"] > move_th and
                                (g["hipy"] - f["hipy"]) / f["torso"] > drop_th)
                    st = [(tt, g) for tt, g in after if strided(g)]
                    if st:
                        ts = st[0][0]
                        ev.append(dict(t=round(ts, 2), x=f["x"], y=f["y"], torso=f["torso"]))
                        while i < len(tr) and tr[i][0] < ts + 2.0:
                            i += 1
                        continue
            i += 1
    return sorted(ev, key=lambda e: e["t"])


def quick_events(trs, m, known=(), stride_th=1.4, rest_lift=-0.6, radius=2.5):
    """足をほとんど上げない素早いモーションの候補: マウンドで立っていた人が大きく踏み出した動き。
    けん制なども入るので、打者の方へボールが飛んだかを確かめてから投球に数える(main)。known: 投球と決まっている時刻"""
    ev = []
    for tr in trs:
        last = -9.0
        for i, (t, f) in enumerate(tr):
            if t < last + 2.0 or f["stride"] <= stride_th: continue
            if np.hypot(f["x"] - m["x"], f["y"] - m["y"]) >= radius * m["torso"] or not 0.75 < f["torso"] / m["torso"] < 1.33: continue
            last = t
            before = [g for tt, g in tr[:i] if t - 1.8 <= tt < t - 0.3]
            if len(before) >= 3 and np.median([g["stride"] for g in before]) < 1.0 and min(g["lift"] for g in before) < rest_lift:
                ev.append(dict(t=round(t, 2), x=f["x"], y=f["y"], torso=f["torso"]))
    out = []
    for e in sorted(ev, key=lambda e: e["t"]):
        if all(abs(e["t"] - t) > 2.5 for t in known) and (not out or e["t"] - out[-1]["t"] >= 1.5):
            out.append(e)
    return out


def lift_events(trs, m, known=(), lift_th=-0.35, rest_lift=-0.6, radius=2.5, delay=0.35):
    """足上げは見えたのに、踏み出しを捉えられなかった動きの候補(骨格が乱れた、コマの間に入った)。
    時刻は足を下ろし始めた delay 秒後(足を上げたまま止める長さは球によって違うので、上げたときからは測らない)。
    quick_events と同じく、ボールで確かめてから数える"""
    ev = []
    for tr in trs:
        last = -9.0
        for i, (t, f) in enumerate(tr):
            if t < last + 2.0 or f["lift"] <= lift_th: continue
            if np.hypot(f["x"] - m["x"], f["y"] - m["y"]) >= radius * m["torso"] or not 0.75 < f["torso"] / m["torso"] < 1.33: continue
            before = [g for tt, g in tr[:i] if t - 1.6 <= tt < t]
            if len(before) >= 3 and np.median([g["stride"] for g in before]) < 1.0 and min(g["lift"] for g in before) < rest_lift:
                last = t_end = t
                for tt, g in tr[i + 1:]:
                    if tt - t_end > 0.45 or g["lift"] < lift_th - 0.2: break
                    t_end = tt
                ev.append(dict(t=round(t_end + delay, 2), x=f["x"], y=f["y"], torso=f["torso"]))
    out = []
    for e in sorted(ev, key=lambda e: e["t"]):
        if all(abs(e["t"] - t) > 2.5 for t in known) and (not out or e["t"] - out[-1]["t"] >= 1.5):
            out.append(e)
    return out


def toward_batter(track):
    """打者への投球か。投球はカメラに近づくので画面上で速くなり、一塁へのけん制は遠ざかるので遅くなる。
    速さは横方向だけで測る(pts は [秒, 横, 縦])。手元の試合では、後半÷前半の横の速さが投球 892 球で 1.39 以上、けん制で 0.5 前後"""
    p = np.array([[float(q[0]), float(q[-2])] for q in track["pts"]])
    t = p[:, 0] - p[0, 0]
    a, v0, _ = np.polyfit(t, p[:, 1], 2)
    return abs(v0 + 2 * a * t[-1]) > abs(v0)


def mound_filter(ev, radius=2.5, ref_torso=None):
    """投手板(最も多くの動作が集まる位置)の動作だけ残す。カメラが少しずつずれても、
    時間的に近い(120秒以内)採用済みの位置からたどって追う。体の大きさが違う人物は除く。"""
    if ref_torso:   # 投手の大きさが分かっていれば、大きさの違う人物は最初から除く
        ev = [e for e in ev if 0.6 < e["torso"] / ref_torso < 1.6]
    if not ev:
        return [], None
    best = max(ev, key=lambda e: sum(np.hypot(f["x"] - e["x"], f["y"] - e["y"]) < radius * e["torso"] for f in ev))
    keep = [e for e in ev if np.hypot(e["x"] - best["x"], e["y"] - best["y"]) < radius * best["torso"]]
    changed = True
    while changed:
        changed = False
        for e in ev:
            if e in keep: continue
            if any(abs(e["t"] - k["t"]) < 120 and np.hypot(e["x"] - k["x"], e["y"] - k["y"]) < radius * k["torso"]
                   and 0.75 < e["torso"] / k["torso"] < 1.33 for k in keep):
                keep.append(e); changed = True
    keep.sort(key=lambda e: e["t"])
    tm = float(np.median([e["torso"] for e in keep]))
    keep = [e for e in keep if 0.75 * tm <= e["torso"] <= 1.33 * tm]
    out = []
    for e in keep:
        if not out or e["t"] - out[-1]["t"] >= 1.5:
            out.append(e)
    return out, dict(x=best["x"], y=best["y"], torso=tm)


def balls_from(video, ev, m, n=6):
    """その位置から打者へ、ボールが飛んだ動作の数(最大 n 回を試す)。返り値 (飛んだ数, 試した数)。
    手前に大きく写った打者などを投手と取り違えていないかを確かめる"""
    import balltrack
    if len(ev) > n:
        ev = [ev[round(i * (len(ev) - 1) / (n - 1))] for i in range(n)]
    try:
        return sum(bool(x) for x in balltrack.track_pitches(video, [e["t"] for e in ev], rotation(video), [dict(m)], ai=False)), len(ev)
    except Exception as e:
        log(f"    ボールを確かめられませんでした({e})")
        return 0, len(ev)


def check_inputs(videos):
    """解析の前に、ffmpeg があるか、動画として読めるかを確かめる。だめなら理由を出して終わる"""
    import shutil, balltrack
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise SystemExit("ffmpeg が見つかりません。ffmpeg と ffprobe を PATH に通してください。")
    for v in videos:
        try:
            balltrack.probe(v)
        except Exception:
            raise SystemExit(f"{os.path.basename(v)} は動画として読めません。ファイルが壊れているか、映像が入っていません。")


def camera_segments(video, move_th=0.5, min_move=4, min_len=20.0):
    """カメラを持ち替え・移動した位置で動画を区切る。返り値: [(t0, t1), ...](動いている最中は除く)。
    キーフレーム(約1秒ごと)だけを 96x96 の白黒で読み、隣どうしの差が大きいキーフレームが
    min_move 枚以上続いた所を「カメラを動かした」とみなす(1〜2枚の手ぶれでは区切らない)。"""
    import re as _re
    S = 96
    p = subprocess.run(["ffmpeg", "-v", "info", "-skip_frame", "nokey", "-i", video, "-an", "-vsync", "vfr",
                        "-vf", f"scale={S}:{S},format=gray,showinfo", "-f", "rawvideo", "-"], capture_output=True, creationflags=NOWIN)
    ts = [float(x) for x in _re.findall(rb"pts_time:\s*([\d.]+)", p.stderr)]
    f = np.frombuffer(p.stdout, np.uint8)
    n = min(len(ts), len(f) // (S * S))
    if n < 10:
        return None
    ts = np.array(ts[:n]); f = f[:n * S * S].reshape(n, S, S).astype(np.float32)
    f = (f - f.mean((1, 2), keepdims=True)) / (f.std((1, 2), keepdims=True) + 1e-6)
    nd = np.abs(f[1:] - f[:-1]).mean((1, 2))
    runs = []
    for i in np.where(nd > move_th)[0] + 1:          # 動いた直後のキーフレーム番号
        if runs and ts[i] - ts[runs[-1][1]] <= 3.0:
            runs[-1][1] = i; runs[-1][2] += 1
        else:
            runs.append([i, i, 1])
    cuts = [(float(ts[i0 - 1]), float(ts[min(i1 + 1, n - 1)])) for i0, i1, k in runs if k >= min_move]
    segs, start = [], 0.0
    end = float(ts[-1]) + 1.0
    for c0, c1 in cuts:
        segs.append((start, c0)); start = c1
    segs.append((start, end))
    segs = [s for s in segs if s[1] - s[0] >= min_len]
    return segs or [(0.0, end)]


def detect_pose(video, body, mode, audio_cands, W, H):
    """骨格で投球を検出。カメラが途中で動いたら区間ごとにマウンド位置を決め直す。
    返り値: (投球リスト[{t: リリース時刻,...}], 情報dict)。情報の quick は、ボールで確かめてから足す候補(quick_events)"""
    info = {"quick": []}
    segs = camera_segments(video) if mode == "pose" else None
    if segs and len(segs) > 1:
        log(f"    カメラが途中で動いています: {len(segs)} 区間に分けて解析 " +
            ", ".join(f"{a:.0f}〜{b:.0f}秒" for a, b in segs))
        info["segments"] = [[round(a, 1), round(b, 1)] for a, b in segs]
    if not segs or len(segs) == 1:
        segs = [None]
    out, seen, total, mounds = [], 0, 0, []

    def crop_of(m):
        tor = m["torso"]
        x0 = int(max(m["x"] - 7 * tor, 0)); y0 = int(max(m["y"] - 9 * tor, 0))
        x1 = int(min(m["x"] + 7 * tor, W)); y1 = int(min(m["y"] + 2.5 * tor, H))
        return (x0, y0, x1 - x0, y1 - y0)

    # 1) 区間ごとに、強い捕球音候補の前後だけ全画面で推定し、マウンド(投手板)の位置と投手の大きさを決める
    found, doubt = [None] * len(segs), [None] * len(segs)
    if mode == "pose":
        for si, seg in enumerate(segs):
            lab = f"[区間{si + 1}] " if seg else ""
            cands = [c for c in audio_cands if seg is None or seg[0] <= c[0] <= seg[1]]
            top = sorted(cands, key=lambda c: -c[1])[:15]
            wins = [(max(t - 3.0, 0), t + 0.3) for t, _ in sorted(top)]
            log(f"    {lab}マウンド位置の推定: 捕球音候補 {len(wins)} 件の前後を全画面で推定")
            fr = pose_frames(video, body, windows=wins) if wins else []
            ev, m = mound_filter(motion_events(tracks(fr)))
            if m and len(ev) >= 2:
                hit, tried = balls_from(video, ev, m)
                if hit * 4 >= tried:
                    found[si] = m
                else:   # ボールがほとんど飛んでいない: 投手ではないかもしれないので、2) でほかの人も試す
                    log(f"    {lab}選んだ位置からボールが飛んでいません({tried}回中{hit}回)。ほかの位置も確かめます")
                    doubt[si] = (hit, len(ev), m)
        ref = float(np.median([m["torso"] for m in found if m])) if any(found) else None
        # 2) 決められなかった区間は、その区間を全画面で推定して探す(他の区間の投手と同じくらいの大きさの人物に限る)
        for si, seg in enumerate(segs):
            if found[si]:
                continue
            lab = f"[区間{si + 1}] " if seg else ""
            if not doubt[si]: log(f"    {lab}捕球音からはマウンド位置を決められないので、全画面で探します(遅い)")
            full = pose_frames(video, body, windows=[seg] if seg else None, label=lab)
            every = motion_events(tracks(full))
            ev, m = mound_filter(every, ref_torso=ref)
            # 動作の多い位置から順に4か所まで、ボールが飛んでいるかを確かめて選ぶ。どこも飛んでいなければ、動作の多さで決める
            best, rest = doubt[si] or (0, 0, None), every
            for _ in range(4):
                e1, m1 = mound_filter(rest)
                if not m1 or len(e1) < 2: break
                best = max(best, (balls_from(video, e1, m1)[0], len(e1), m1), key=lambda b: b[:2])
                rest = [e for e in rest if np.hypot(e["x"] - m1["x"], e["y"] - m1["y"]) >= 2.5 * m1["torso"]]
            if best[0] or doubt[si]:
                m = best[2] if best[0] else doubt[si][2]
                found[si] = m
            elif m and len(ev) >= 2:
                found[si] = m
            else:
                log(f"    {lab}マウンド位置を決められませんでした。全画面の結果を使います")
                info["fallback_full"] = True
                found[si] = ("full", ev)

    # 3) マウンド周辺だけを推定して投球を数える
    for si, seg in enumerate(segs):
        lab = f"[区間{si + 1}] " if seg else ""
        m0 = found[si]
        if isinstance(m0, tuple):
            out += m0[1]
            continue
        crop = crop_of(m0) if m0 else None
        if m0:
            mounds.append(dict(x=round(m0["x"]), y=round(m0["y"]), torso=round(m0["torso"], 1), crop=crop, segment=seg))
            log(f"    {lab}マウンド: x={m0['x']:.0f} y={m0['y']:.0f} 胴長{m0['torso']:.0f}px → 推定範囲 {crop[2]}x{crop[3]}")
        fr = pose_frames(video, body, crop=crop, windows=[seg] if seg else None, label=lab)
        trs = tracks(fr)
        ev, m = mound_filter(motion_events(trs))
        out += ev
        if m0:
            q = quick_events(trs, m0, [e["t"] for e in ev])
            info["quick"] += sorted(q + lift_events(trs, m0, [e["t"] for e in ev + q]), key=lambda e: e["t"])
        if crop and len(ev) >= 3:   # 位置は、数えた投球全部の真ん中にする(捕球音の候補だけで決めた最初の位置は、ずれることがある)
            mounds[-1].update(x=round(float(np.median([e["x"] for e in ev]))), y=round(float(np.median([e["y"] for e in ev]))))
        if crop and m:
            # 推定範囲内に投手らしい人物が写っている割合(カメラが大きく動くと下がる)
            tor = m["torso"]
            seen += sum(any(f and 0.75 < f["torso"] / tor < 1.33 for f in (feats(p, s) for p, s in zip(kp, sc)))
                        for _, kp, sc in fr)
            total += len(fr)
    if mounds:
        info["mound"] = mounds[0] if len(mounds) == 1 else max(mounds, key=lambda d: d["segment"][1] - d["segment"][0])
        if len(mounds) > 1:
            info["mounds"] = mounds
    if total:
        info["pitcher_visible"] = round(seen / total, 2)
        if info["pitcher_visible"] < 0.4:
            info["warning"] = (f"推定範囲に投手が写っていたのは {info['pitcher_visible']:.0%} だけでした。"
                               "カメラが大きく動いた可能性があります。--mode pose-full を試してください。")
    out.sort(key=lambda e: e["t"])
    return out, info


# ---------- 照合・出力 ----------
_ROT = {}


ROT_OVERRIDE = None   # --rotate で指定されたら 'cw' / 'ccw' / 'none'


PROXY_ENCODERS = (("nv12", ["h264_mf", "-b:v", "3M"]), ("yuv420p", ["libopenh264", "-b:v", "3M"]),
                  ("yuv420p", ["libx264", "-preset", "veryfast", "-crf", "23"]))


def start_proxy(video, path):
    """確認画面用の軽い動画(長辺1280・H.264・0.5秒ごとにキーフレーム)を作り始める。
    iPhone の動画はコマの間隔が一定でない。全部のコマを元の時刻のまま(passthrough と 1/30000 秒刻みで)変換しないと、後ろのほうで1〜2コマ遅れ、重ねる線がずれる。
    HEVC 拡張機能のない PC でも再生でき、シークやコマ送りも速い。返り値は終わるのを待つ関数"""
    def run():
        for pix, enc in PROXY_ENCODERS:
            for hw in (["-hwaccel", "d3d11va"], []):
                r = subprocess.run(["ffmpeg", "-v", "error", "-y", *hw, "-i", video, "-map", "0:v:0", "-map", "0:a:0?",
                                    "-vf", f"scale='if(gt(iw,ih),min(1280,iw),-2)':'if(gt(iw,ih),-2,min(1280,ih))',format={pix}", "-fps_mode", "passthrough", "-enc_time_base", "1:30000", "-c:v", enc[0], *enc[1:], "-g", "15",
                                    "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", path + ".tmp.mp4"],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   creationflags=NOWIN)
                if r.returncode == 0 and os.path.getsize(path + ".tmp.mp4") > 0:
                    os.replace(path + ".tmp.mp4", path)
                    return True
        if os.path.exists(path + ".tmp.mp4"):
            os.remove(path + ".tmp.mp4")
        return False
    import threading
    box = {}
    th = threading.Thread(target=lambda: box.setdefault("ok", run()), daemon=True)
    th.start()

    def wait():
        if th.is_alive():
            log("    確認用の動画を作成中…")
        th.join()
        return box.get("ok", False)
    return wait


def standing(kp, sc):
    """まっすぐ立って見える人の数(肩が上、足首が下で、体がほぼ縦)"""
    n = 0
    for p, s in zip(np.asarray(kp).reshape(-1, 17, 2), np.asarray(sc).reshape(-1, 17)):
        a = p[[15, 16]].mean(0) - p[[5, 6]].mean(0)
        n += bool(min(s[KEY]) >= 0.3 and a[1] > 1.5 * abs(a[0]))
    return n


def rotation(video, body=None):
    """横向きで撮ったのに縦向き(回転情報なし)で保存された動画を見分ける。返り値: 'ccw' / 'cw' / None
    縦長なら、両方に回してみて、まっすぐ立つ人が多く写る方にする(body: 骨格推定。5コマで試す)。
    それで決まらないときは左右の端(幅1/12)の青み(B-R)を比べ、空のある側が上に来るよう回す。
    どちらでも判断しにくいときは多数派の反時計回りにして警告する(--rotate で上書き可)。"""
    if video in _ROT:
        return _ROT[video]
    import cv2
    cap = cv2.VideoCapture(video)
    import balltrack
    w, h = balltrack.probe(video)[:2]   # 回転情報に従って回した後の大きさ(OpenCV が返すコマと同じ向き)
    rot = None
    if ROT_OVERRIDE:
        rot = None if ROT_OVERRIDE == "none" else ROT_OVERRIDE
    elif h > w:
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1
        L = R = 0.0
        up = {"ccw": 0, "cw": 0}
        for k in range(5):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (k + 0.5) / 5))
            ok, fr = cap.read()
            if not ok:
                continue
            s = fr[..., 0].astype(np.float32) - fr[..., 2].astype(np.float32)
            e = s.shape[1] // 12
            L += s[:, :e].mean() / 5; R += s[:, -e:].mean() / 5
            if body is not None:
                for r in up: up[r] += standing(*body(_apply_rot(fr, r)))
        best = max(up, key=up.get)
        sure = up[best] >= 5 and up[best] >= 3 * min(up.values())
        rot = best if sure else "cw" if L - R >= 15 else "ccw"
        msg = f"    {os.path.basename(video)}: 横倒しで保存された動画とみなし {'反時計' if rot == 'ccw' else '時計'}回りに90°回転して解析します"
        if not sure and abs(R - L) < 15:
            msg += "(向きの判定に自信なし: 結果がおかしければ --rotate cw/ccw を指定)"
        log(msg)
    cap.release()
    _ROT[video] = rot
    return rot


def _apply_rot(fr, rot):
    import cv2
    if rot == "ccw":
        return cv2.rotate(fr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rot == "cw":
        return cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)
    return fr


def thumb(video, t, path):
    vf = {"ccw": "transpose=2,", "cw": "transpose=1,"}.get(rotation(video), "") + "scale=320:-1"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(t, 0):.2f}", "-i", video,
                    "-frames:v", "1", "-vf", vf, path], creationflags=NOWIN)


def video_size(video):
    import balltrack
    w, h = balltrack.probe(video)[:2]   # 回転情報に従って回した後の大きさ
    return (h, w) if rotation(video) else (w, h)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="+", help="動画(1イニングが複数ファイルなら撮影順に並べる)")
    ap.add_argument("--date"); ap.add_argument("--inning")
    ap.add_argument("--device", choices=["auto", "cpu", "dml"], default="auto",
                    help="骨格推定の実行先(既定 auto: onnxruntime-directml が入っていれば GPU)")
    ap.add_argument("--rotate", choices=["auto", "cw", "ccw", "none"], default="auto",
                    help="横倒しで保存された縦長動画の回転(既定 auto: 人の立つ向きと空の位置から自動判定)")
    ap.add_argument("--expected", type=int, help="記録上の球数(検出数と比べる)")
    ap.add_argument("--mode", choices=["pose", "pose-full", "audio"], default="pose")
    ap.add_argument("--no-pose", action="store_true", help="--mode audio と同じ(旧オプション)")
    ap.add_argument("--th", type=float, default=21.0, help="audio: 捕球音の閾値 dB(下げると拾いやすく、誤検出も増える)")
    ap.add_argument("--lead", type=float, default=4.0, help="開始秒 = 捕球時刻 - lead(捕球 ≒ リリース + 0.5秒)")
    ap.add_argument("--out", default="pitchcut_out")
    a = ap.parse_args(argv)
    global ROT_OVERRIDE
    if a.rotate != "auto":
        ROT_OVERRIDE = a.rotate
    if a.no_pose:
        a.mode = "audio"

    os.makedirs(a.out, exist_ok=True)
    check_inputs(a.video)
    if a.device == "cpu": os.environ["PITCHCUT_BALL_CPU"] = "1"   # ボールを探す AI も CPU で動かす
    body = None
    if a.mode != "audio":
        import onnxruntime, rtmlib.tools.base as rb
        from rtmlib import Body
        rb.RTMLIB_SETTINGS["onnxruntime"]["dml"] = "DmlExecutionProvider"   # rtmlib に DirectML の設定がないので足す
        onnxruntime.set_default_logger_severity(3)   # 「一部のノードは CPU で実行」等の警告を出さない
        dev = a.device
        if dev == "auto":
            dev = "dml" if "DmlExecutionProvider" in onnxruntime.get_available_providers() else "cpu"
        log(f"骨格推定: {'GPU (DirectML)' if dev == 'dml' else 'CPU'}")
        det, pose = model_paths()
        def mk(d):
            b = Body(det=det, det_input_size=(416, 416), pose=pose, pose_input_size=(192, 256),
                     mode="lightweight", backend="onnxruntime", device=d)
            b(np.zeros((256, 256, 3), np.uint8))   # GPU で実際に動くかを1回試す
            return b
        try:
            body = mk(dev)
        except Exception as e:
            if dev == "cpu":
                raise
            log(f"GPU で骨格推定を動かせなかったので CPU で続けます({type(e).__name__})")
            body = mk("cpu")

    pitches, vinfo, t_start = [], [], time.time()
    skel = {}   # 球ごとの投手の骨格(画面で映像に重ねる)
    for vi, video in enumerate(a.video):
        name = os.path.basename(video)
        if [os.path.basename(x) for x in a.video].count(name) > 1:   # 別のフォルダに同じ名前の動画があっても、球と動画を取り違えないように
            name = f"{vi + 1}_{name}"
        log(f"[{vi + 1}/{len(a.video)}] {name}")
        proxy = f"proxy_{vi}.mp4"
        proxy_done = start_proxy(video, os.path.join(a.out, proxy))   # 解析と並行して作る
        x = load_audio(video)
        cands = catch_candidates(x, a.th) if x is not None else []
        dur = len(x) / SR if x is not None else None
        log(f"    捕球音候補 {len(cands)} 件" + (f"(音声 {dur:.0f}秒)" if dur else "(音声トラックなし)"))
        info = dict(video=name, path=os.path.abspath(video), audio_candidates=len(cands), rotate=rotation(video, body))
        if a.mode == "audio":
            ev = [dict(t=round(t - 0.5, 2), score=s) for t, s in cands]   # 捕球 → リリースに換算
        else:
            W, H = video_size(video)
            ev, more = detect_pose(video, body, a.mode, cands, W, H)
            quick = more.pop("quick")
            info.update(more)
            if "warning" in more:
                log("    注意: " + more["warning"])
        log(f"    投球と判定: {len(ev)} 球")
        info["pitches"] = len(ev)
        if ev and a.mode != "audio":
            try:
                import balltrack
                tr = balltrack.track_pitches(video, [e["t"] for e in ev], info.get("rotate"), balltrack.mounds_of(info), log)
                homes = [(e["t"], x["home"]) for e, x in zip(ev, tr) if x]
                if quick and homes:   # 素早いモーションと、踏み出しを見失った候補は、ボールが打者へ飛んだものだけを投球に足す(けん制は除く)
                    more = balltrack.track_pitches(video, [e["t"] for e in quick], info.get("rotate"), balltrack.mounds_of(info), log, known=homes, ai=False)
                    hit = [(e, x) for e, x in zip(quick, more) if x and toward_batter(x)]
                    if hit:
                        both = sorted([*zip(ev, tr), *hit], key=lambda q: q[0]["t"])
                        ev, tr = [q[0] for q in both], [q[1] for q in both]
                        info["pitches"] = len(ev)
                        info["quick"] = [e["t"] for e, _ in hit]   # 候補から足した球
                    log(f"    見落としかもしれない動き {len(quick)} 件のうち、打者へ投げた {len(hit)} 球を足しました")
                size = balltrack.probe(video)
                for e, x in zip(ev, tr):
                    if x:
                        if body is not None:
                            try:
                                x["zone"] = balltrack.batter_body(video, x, info.get("rotate"), body, size)
                            except Exception:
                                pass
                        e["track"] = x
                import ballnet
                used = balltrack.ORDER != "old" and ballnet.net()
                if used: info["ball_model"] = ballnet.MODEL
                log(f"    投球の軌跡: {sum(1 for x in tr if x)}/{len(ev)} 球" + (f"(AI は{ballnet.MODEL}号)" if used else ""))
            except Exception as e:
                log(f"    注意: 投球の軌跡を取れませんでした({e})")
            if body is not None:
                try:
                    import balltrack, mechanics
                    size = balltrack.probe(video)
                    W = size[1] if info.get("rotate") in ("ccw", "cw") else size[0]
                    order = sorted(ev, key=lambda e: not (e.get("track") or {}).get("release"))
                    arms = []
                    for e in order:
                        hint = max(set(arms), key=arms.count) if arms and not (e.get("track") or {}).get("release") else None
                        try:
                            e["mech"] = mechanics.measure_pitch(video, info, {"name": name, **e}, body, size, W, hint, keep=True)
                        except Exception:
                            e["mech"] = None
                        s = (e["mech"] or {}).pop("_pose", None)
                        try:
                            import poses
                            skel[f"{name}|{e['t']:.2f}"] = poses.settle(video, e, s) or {}
                        except Exception:
                            skel[f"{name}|{e['t']:.2f}"] = s or {}
                        if e["mech"] and (e.get("track") or {}).get("release"): arms.append(e["mech"]["arm"])
                    log(f"    投球動作: {sum(1 for e in ev if e.get('mech'))}/{len(ev)} 球")
                except Exception as e:
                    log(f"    注意: 投球動作を測れませんでした({e})")
        if proxy_done():
            info["proxy"] = proxy
        else:
            log("    注意: 確認用の動画を作れませんでした(元の動画で再生します)")
        vinfo.append(info)
        for e in ev:
            pitches.append(dict(video=video, name=name, t=e["t"], **({"track": e["track"]} if e.get("track") else {}), **({"mech": e["mech"]} if e.get("mech") else {})))

    n_rec = a.expected
    match = n_rec is not None and n_rec == len(pitches)
    msg = f"検出{len(pitches)}球/記録{n_rec}球" if n_rec is not None else f"検出{len(pitches)}球"
    log(msg + (f" → {'一致' if match else '不一致'}" if n_rec is not None else ""))
    hint = ""
    if n_rec is not None and len(pitches) == n_rec - 1 and pitches and pitches[0]["t"] > 3:
        hint = ("1球足りません。録画開始の時点で1球目を投げ終えている(足上げが写っていない)ことがよくあります。"
                "動画の冒頭を確認してください。")
        log("    ヒント: " + hint)

    # 検出した球の一覧
    with open(os.path.join(a.out, "pitches.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["番号", "動画ファイル名", "リリース時刻(秒)", "開始秒"])
        for i, p in enumerate(pitches):
            w.writerow([i + 1, p["name"], p["t"], round(max(p["t"] + 0.5 - a.lead, 0), 1)])

    # 確認用レポート(サムネイルはリリース直前)
    cells = []
    for i, p in enumerate(pitches):
        png = f"p{i:03d}.png"; thumb(p["video"], p["t"] - 0.3, os.path.join(a.out, png))
        cells.append(f'<div class="c"><img src="{png}"><b>{i + 1}. {html.escape(p["name"])} {p["t"]:.1f}s</b></div>')
    notes = "".join(f"<li>{html.escape(v['video'])}: {v['pitches']}球"
                    + (f" / 注意: {html.escape(v['warning'])}" if v.get("warning") else "") + "</li>" for v in vinfo)
    with open(os.path.join(a.out, "report.html"), "w", encoding="utf-8") as f:
        f.write(f"""<!doctype html><meta charset=utf-8><title>pitchcut {html.escape(a.date or '')} {html.escape(a.inning or '')}</title>
<style>body{{font:14px sans-serif;margin:16px}}.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:8px}}
.c{{border:2px solid #2a7;padding:4px}}img{{width:100%}}</style>
<h1>{html.escape(a.date or '')} {html.escape(a.inning or '')}(検出方式: {a.mode})</h1>
<p><b>{msg}</b>。サムネイルはリリース直前(投手が投げているはず)。</p>{'<p><b>ヒント:</b> ' + html.escape(hint) + '</p>' if hint else ''}<ul>{notes}</ul><div class=g>{''.join(cells)}</div>""")
    if skel:
        try:
            import poses
            poses.save(a.out, skel)
        except Exception as e:
            log(f"    注意: 骨格を保存できませんでした({e})")
    with open(os.path.join(a.out, "result.json.tmp"), "w", encoding="utf-8") as f:
        json.dump({"summary": msg, "match": match, "mode": a.mode, "videos": vinfo,
                   "n_rec": n_rec, "hint": hint, "date": a.date, "inning": a.inning, "lead": a.lead,
                   "pitches": [{**{k: v for k, v in p.items() if k != "video"}, "start": round(max(p["t"] + 0.5 - a.lead, 0), 1)}
                               for p in pitches]},
                  f, ensure_ascii=False, indent=1)
    os.replace(os.path.join(a.out, "result.json.tmp"), os.path.join(a.out, "result.json"))
    log(f"出力: {a.out}/report.html, pitches.csv, result.json  (所要 {time.time() - t_start:.0f}秒)")


if __name__ == "__main__":
    main()
