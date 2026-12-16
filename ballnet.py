"""自前で学習した AI で、コマごとのボールの候補を出す。学習は pitchcut-ml。
1号(小さくて速い。既定)と 2号(WASB の構造。3〜4倍重い)があり、環境変数 PITCHCUT_BALL=2 で 2号に切り替わる。
学習し直したら、assets の同じ名前のファイルを差し替える。ファイルがなければ AI は使わない"""
import os, sys, threading
import cv2
import numpy as np
import balltrack as B

THR = 0.3                       # これより確からしい点だけを候補にする
UP, DOWN = 0.22, 0.14           # マウンドと打者を結ぶ帯の上下(距離に対する割合)。303球のボールは -0.16〜+0.10 に収まっていた
MODELS = {"1": ("ball.onnx", 4), "2": ("ball2.onnx", 1)}   # ファイル, 一度に計算するコマ数(2号は GPU のメモリを多く使う)
MODEL = os.environ.get("PITCHCUT_BALL", "1")
_lock, _net = threading.Lock(), {}


def net():
    """(セッション, GPU か)。モデルや onnxruntime がなければ None"""
    with _lock:
        if "s" not in _net:
            try:
                p = os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))), "assets", MODELS[MODEL][0])
                if not os.path.exists(p) and "PITCHCUT_BALL" not in os.environ:   # AI を入れていない版。失敗ではないので error は残さない
                    _net["s"] = None; return None
                import onnxruntime as ort
                gpu = "DmlExecutionProvider" in ort.get_available_providers() and not os.environ.get("PITCHCUT_BALL_CPU")
                o = ort.SessionOptions(); o.log_severity_level = 3
                if gpu: o.enable_mem_pattern = False
                _net["s"] = ort.InferenceSession(p, o, providers=["DmlExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]), gpu
            except Exception as e:
                _net["s"], _net["error"] = None, f"{type(e).__name__}: {e}"
        return _net["s"]


def error(): return _net.get("error")


def run(X):
    """推論。GPU が途中で落ちたら、CPU に切り替えて続ける"""
    with _lock:
        s, gpu = _net["s"]
        try:
            return s.run(None, {"x": X})[0]
        except Exception:
            if not gpu: raise
            import onnxruntime as ort
            o = ort.SessionOptions(); o.log_severity_level = 3
            s = ort.InferenceSession(s._model_path, o, providers=["CPUExecutionProvider"]); _net["s"] = s, False
            return s.run(None, {"x": X})[0]


def points(p, k=6):
    """確率の地図 → 点(重心)。強い順に k 個まで"""
    n, lab, st, _ = cv2.connectedComponentsWithStats((p > .1).astype(np.uint8), 8); out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        q = p[y:y+h, x:x+w] * (lab[y:y+h, x:x+w] == i); s = q.sum(); yy, xx = np.mgrid[y:y+h, x:x+w]
        if q.max() >= THR: out.append((float(q.max()), float((q * xx).sum() / s), float((q * yy).sum() / s)))
    return [(x, y) for _, x, y in sorted(out, reverse=True)[:k]]


def find(F, m, home):
    """コマの列 → コマごとの候補の点。ボールの通る帯だけを調べる"""
    net()
    T, H, W = F.shape; L = np.linalg.norm(home - m)
    y0, y1 = int(max(min(m[1], home[1]) - UP * L, 0)), int(min(max(m[1], home[1]) + DOWN * L, H))
    F = F[:, y0:y1]; h, w = F.shape[1:]
    g = ((0, -h % 8), (0, -w % 8))
    med, hi = (np.pad(a, g, mode="edge").astype(np.float32) for a in B.background(F))
    A = (np.pad(F, ((0, 0), *g), mode="edge").astype(np.float32) - med) / 40
    still = np.stack([(med - 128) / 64, (hi - med) / 20])
    C = [[] for _ in range(T)]; n = MODELS[MODEL][1]
    for k in range(2, T - 2, n):
        ks = range(k, min(k + n, T - 2))
        X = np.stack([np.concatenate([A[j-2:j+3], still]) for j in ks])
        P = run(X)
        for j, p in zip(ks, P): C[j] = [(x, y + y0) for x, y in points(p[:h, :w])]
    return C


def track(F, m, home, part=False):
    """コマの列 → (線,) か ([],)。balltrack.along と同じ受け渡し"""
    return (B.link2(find(F, m, home), m, home, None, .25, None, part=part),)
