"""投球だけの動画を書き出す(1球ずつのファイル、または1本につないだもの)。元の動画の大きさのまま作り直す"""
import os, re, shutil, subprocess, threading, time
import balltrack

AFTER = 2.0      # リリースの何秒後まで入れるか
ROOT = os.path.join(os.path.expanduser("~"), "Videos", "pitchcut")
STATE = {}       # run → {busy, done, total, dir, error}
STOP = set()
LOCK = threading.Lock()
VF = {"ccw": "transpose=2,", "cw": "transpose=1,"}


def safe(s):
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "", str(s or "")).strip(" .")[:80]


def new_dir(name):
    """前に書き出したものには混ぜず、同じ名前があれば番号を付ける"""
    base = os.path.join(ROOT, safe(name) or "pitchcut"); d = base; n = 2
    while os.path.exists(d):
        d = f"{base} ({n})"; n += 1
    os.makedirs(d)
    return d


def encoders(w, h, fps):
    rate = f"{max(4, min(60, round(w * h * fps / 1920 / 1080 / 30 * 12)))}M"   # 1080p・30コマで 12Mbps
    return (("nv12", ["h264_mf", "-b:v", rate]), ("yuv420p", ["libopenh264", "-b:v", rate]),
            ("yuv420p", ["libx264", "-preset", "veryfast", "-crf", "18"]))


def run(args):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", creationflags=balltrack.NOWIN)


def has_audio(video):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", video],
                       capture_output=True, text=True, creationflags=balltrack.NOWIN)
    return bool(p.stdout.strip())


def cut(src, rot, a, b, out, size, fit=None, first=0):
    """src の a〜b 秒を out に作る。fit=(幅, 高さ, fps) なら、つなげるように大きさ・コマ数・音の形をそろえる。
    first: 何番目の作り方から試すか。返り値: 使えた作り方の番号(つなぐ球をそろえるため)"""
    w, h, fps = fit or size
    vf = VF.get(rot, "") + (f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps:.4f}," if fit
                            else "crop=trunc(iw/2)*2:trunc(ih/2)*2,")
    silent = fit and not has_audio(src)
    err = ""
    for k, (pix, enc) in enumerate(encoders(w, h, fps)):
        if k < first: continue
        for hw in (["-hwaccel", "d3d11va"], []):
            r = run([*hw, "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", src,
                     *(["-f", "lavfi", "-t", f"{b - a:.3f}", "-i", "anullsrc=r=48000:cl=stereo"] if silent else []),
                     "-map", "0:v:0", "-map", "1:a:0" if silent else "0:a:0?", "-map_metadata", "-1",
                     "-vf", f"{vf}format={pix}", "-c:v", enc[0], *enc[1:], "-g", "15",
                     "-c:a", "aac", "-b:a", "160k", *(["-ar", "48000", "-ac", "2"] if fit else []), "-movflags", "+faststart", out])
            if r.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 1000:
                return k
            err = (r.stderr or "").strip().splitlines()[-1:] or [""]; err = err[0]
    raise RuntimeError("動画を書き出せませんでした" + (f"({err[:200]})" if err else ""))


def source(v, run_dir):
    """元の動画。なければ確認用の動画"""
    for p in (v.get("path") or "", os.path.join(run_dir, os.path.basename(v.get("proxy") or "-"))):
        if os.path.isfile(p): return p
    raise RuntimeError(f"元の動画が見つかりません: {v.get('video')}")


def work(jid, run_dir, videos, items, one, title, opener):
    st = STATE[jid]; tmp = None
    try:
        vids = {v["video"]: v for v in videos}; info = {}
        for it in items:
            if it["name"] not in info:
                if it["name"] not in vids: raise RuntimeError(f"元の動画が見つかりません: {it['name']}")
                v = vids[it["name"]]; src = source(v, run_dir); w, h, fps = balltrack.probe(src)
                if v.get("rotate") in VF: w, h = h, w
                info[it["name"]] = (src, v.get("rotate"), (w // 2 * 2, h // 2 * 2, fps if 1 < fps <= 240 else 30.0))
        st["dir"] = d = new_dir(title)
        tmp = os.path.join(d, ".tmp"); os.makedirs(tmp)
        fit = info[items[0]["name"]][2] if one else None
        made, last, k0, mixed = [], {}, 0, False
        for i, it in enumerate(items):
            if jid in STOP: raise InterruptedError
            src, rot, size = info[it["name"]]
            t = float(it["t"]); b = t + AFTER
            a = max(0.0, min(float(it["start"]), t - 0.5))
            if one: a = max(a, min(last.get(it["name"], 0.0), t - 0.5)); last[it["name"]] = b   # 次の球と重なる所は二度入れない
            p = os.path.join(tmp, f"{i:03d}.mp4")
            k = cut(src, rot, a, b, p, size, fit, k0 if one else 0)
            if one and made and k != k0: mixed = True   # 途中から作り方が変わった球はそのままつなぐと乱れるので、最後に作り直す
            k0 = k
            if one: made.append(p)
            else: os.replace(p, os.path.join(d, f"{i + 1:02d}{'_' + safe(it['label']) if safe(it.get('label')) else ''}.mp4"))
            st["done"] = i + 1
        if one:
            lst = os.path.join(tmp, "list.txt")
            with open(lst, "w", encoding="utf-8") as f: f.writelines(f"file '{os.path.basename(p)}'\n" for p in made)
            out = os.path.join(tmp, "all.mp4")
            ways = [["-vf", f"format={pix}", "-c:v", enc[0], *enc[1:], "-g", "15", "-c:a", "aac", "-b:a", "160k"] for pix, enc in encoders(*fit)] if mixed else [["-c", "copy"]]
            for w in ways:
                r = run(["-f", "concat", "-safe", "0", "-i", lst, *w, "-movflags", "+faststart", out])
                if r.returncode == 0: break
            if r.returncode: raise RuntimeError("動画をつなげませんでした(" + (r.stderr or "").strip()[-200:] + ")")
            os.replace(out, os.path.join(d, f"{safe(title) or 'pitchcut'}.mp4"))
        shutil.rmtree(tmp, ignore_errors=True)
        if opener: opener(d)
    except InterruptedError:
        st["stopped"] = True
    except Exception as e:
        st["error"] = str(e) or type(e).__name__
    finally:
        if tmp: shutil.rmtree(tmp, ignore_errors=True)
        if st.get("dir") and os.path.isdir(st["dir"]) and not os.listdir(st["dir"]): os.rmdir(st["dir"])
        st["busy"] = False; STOP.discard(jid)


def start(jid, run_dir, videos, items, one, title, opener=None):
    with LOCK:
        if STATE.get(jid, {}).get("busy"): return STATE[jid]
        if not items: raise ValueError("書き出す球がありません")
        STOP.discard(jid)
        STATE[jid] = {"busy": True, "done": 0, "total": len(items), "dir": None, "error": None}
    threading.Thread(target=work, args=(jid, run_dir, videos, items, one, title, opener), daemon=True).start()
    return STATE[jid]


def stop(jid):
    if STATE.get(jid, {}).get("busy"): STOP.add(jid)


def busy():
    return any(s["busy"] for s in STATE.values())


def stop_all(wait=15):
    """アプリを閉じるとき: 作りかけのファイルを片付けてから終わる"""
    for j in list(STATE): stop(j)
    t = time.time()
    while busy() and time.time() - t < wait: time.sleep(0.1)
