"""pitchcut のアプリ。専用ウィンドウ(Windows 標準の WebView2)で画面を開く。

  python pitchcut_app.py [--videos 動画フォルダ] [--port 8765] [--browser]

--browser を付けるか pywebview が無いときは、いつものブラウザで開く。

できること
  - 動画フォルダからイニングを選んで解析(日付・イニングはフォルダ名とファイル名から自動で埋める)
  - 結果の確認: 投球ごとに動画をその位置から再生、誤検出の削除・見逃しの追加
  - 球種・コースの入力と CSV 書き出し
"""
import argparse, functools, json, os, re, subprocess, sys, threading, time, urllib.parse, uuid, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

FROZEN = getattr(sys, "frozen", False)
HERE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))     # app/ と models/ のある場所
EXE_DIR = os.path.dirname(sys.executable) if FROZEN else HERE                  # 同梱の ffmpeg を探す場所
from datadir import DATA, RUNS
import exchange
CONFIG = os.path.join(DATA, "config.json")
VIDEO_EXT = (".mov", ".mp4", ".m4v", ".avi", ".mkv")
ZEN = str.maketrans("０１２３４５６７８９", "0123456789")
CFG = {"videos": os.path.normpath(os.path.expanduser("~/Videos"))}
EDITION = "pitchcut"   # 2つ目の起動を見分ける名前
UI = [False]         # 専用ウィンドウで使うなら True
JOBS = {}            # job_id -> {"proc"}
WINDOW = None        # アプリ版のウィンドウ(ブラウザで開いているときは None)


def use_bundled_ffmpeg():
    """exe と同じフォルダ(または ffmpeg/ の下)に ffmpeg.exe があれば、それを使う"""
    for d in (os.path.join(EXE_DIR, "ffmpeg"), EXE_DIR):
        if os.path.exists(os.path.join(d, "ffmpeg.exe")):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            return


def analyze_cmd():
    """解析は別プロセスで動かす(exe 版は自分自身を --analyze 付きで起動)"""
    return [sys.executable, "--analyze"] if FROZEN else [sys.executable, os.path.join(HERE, "pitchcut.py")]


# ---------- 設定 ----------
def load_config():
    c = read_json(CONFIG) or {}
    if c.get("videos"):
        CFG["videos"] = c["videos"]


def save_config():
    os.makedirs(DATA, exist_ok=True)
    write_json(CONFIG, {"videos": CFG["videos"]}, indent=1)


def pick_folder():
    """フォルダ選択ダイアログ(Windows 標準)を出す。キャンセルなら None"""
    if WINDOW:
        import webview
        r = WINDOW.create_file_dialog(webview.FOLDER_DIALOG, directory=CFG["videos"] if os.path.isdir(CFG["videos"]) else "")
        return os.path.abspath(r[0]) if r else None
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    try:
        d = filedialog.askdirectory(initialdir=CFG["videos"] if os.path.isdir(CFG["videos"]) else None,
                                    title="動画フォルダを選ぶ", parent=root)
    finally:
        root.destroy()
    return os.path.abspath(d) if d else None


# ---------- 動画一覧 ----------
def guess_date(folder, fname):
    """フォルダ名を優先(ファイル名の年が間違っていることがある)。'YYYY/MM/DD' か ''"""
    for s in (folder, fname):
        m = re.match(r"(\d{4})[_\-.](\d{1,2})[_\-.]-?(\d{1,2})", s)
        if m:
            return f"{m.group(1)}/{int(m.group(2)):02d}/{int(m.group(3)):02d}"
    return ""


def group_files(full, files):
    groups = {}
    for f in files:
        m = re.search(r"_([0-9０-９]+)回([表裏]?)", f) or re.match(r"([0-9０-９]+)回([表裏]?)", f)
        key = (int(m.group(1).translate(ZEN)), m.group(2)) if m else (None, f)
        groups.setdefault(key, []).append(f)
    items = [{"label": h if n is None else f"{n}回{h}", "inning_no": n, "half": "" if n is None else h,
              "files": v, "paths": [os.path.join(full, f) for f in v]}
             for (n, h), v in groups.items()]
    items.sort(key=lambda x: (x["inning_no"] is None, x["inning_no"] or 0, x["label"]))
    return items


def list_videos():
    root = CFG["videos"]
    out = []
    if not os.path.isdir(root):
        return {"root": root, "folders": [], "error": "動画フォルダが見つかりません"}
    here = sorted(f for f in os.listdir(root) if f.lower().endswith(VIDEO_EXT))
    if here:   # フォルダ直下の動画もひとまとまりとして出す
        out.append({"folder": os.path.basename(root.rstrip("\\/")) or root, "date": guess_date(os.path.basename(root), here[0]),
                    "items": group_files(root, here)})
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if not os.path.isdir(full):
            continue
        try:
            files = sorted(f for f in os.listdir(full) if f.lower().endswith(VIDEO_EXT))
        except OSError:
            continue
        if files:
            out.append({"folder": d, "date": guess_date(d, files[0]), "items": group_files(full, files)})
    return {"root": root, "folders": out}


FILES = threading.RLock()   # 読んでいる最中の置き換えは Windows では失敗するので、読み書きを1つずつにする


def patient(fn, sec=2.0):
    """ほかのプロセスがファイルをつかんでいて失敗したら、少し待ってやり直す"""
    t = time.time()
    while True:
        try:
            return fn()
        except PermissionError:
            if time.time() - t > sec: raise
            time.sleep(0.05)


def write_json(path, obj, **kw):
    """一時ファイルに書いてから置き換える(書きかけを読まれないように)"""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"   # 同時に保存しても一時ファイルが重ならない
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, **kw)
        f.flush(); os.fsync(f.fileno())   # 停電などで 0 バイトのファイルが残らないように
    try:
        with FILES: patient(lambda: os.replace(tmp, path))
    except OSError:
        os.remove(tmp); raise


ACTIVE = [0]   # 処理中の POST の数


def kill_tree(proc):
    """解析のプロセスを、確認用動画を作っている ffmpeg などの子プロセスごと止める"""
    if proc.poll() is not None:
        return
    try:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=15)
    except Exception:
        pass
    if proc.poll() is None:
        proc.terminate()


def read_json(path):
    """JSON の中身。ファイルがないか壊れていれば None。あるのに読めないときは、空と間違えないようにエラーにする"""
    def rd():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    try:
        with FILES: return patient(rd)
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return None


# ---------- 新しい動画の自動解析 ----------
AUTO_PATH = os.path.join(DATA, "auto.json")
AUTO_SEEN = {}   # パス → 前に見たときの大きさ(コピーが終わったかを見る)


def auto_cfg():
    c = read_json(AUTO_PATH)
    if not isinstance(c, dict):
        c = {"on": True, "since": time.time()}   # 初めて使うときから後に置かれた動画だけを対象にする
        os.makedirs(DATA, exist_ok=True); write_json(AUTO_PATH, c)
    return c


def vkeys(x):
    """動画の目印: 置き場所と、名前・大きさ・更新時刻。フォルダの名前を変えても同じ動画と分かるように"""
    out = {os.path.normcase(os.path.abspath(x))}
    try:
        s = os.stat(x); out.add(f"{os.path.basename(x).lower()}|{s.st_size}|{int(s.st_mtime)}")
    except OSError:
        pass
    return out


def auto_params(folder, it):
    """自動解析に渡す中身。球数の照合なしで解析する(イニングの表裏は確認画面で直せる)"""
    p = {"paths": it["paths"], "date": folder["date"], "inning": it["label"], "source": "none", "auto": True}
    return p


def auto_tick():
    c = auto_cfg()
    if not c.get("on") or any(j["proc"].poll() is None for j in list(JOBS.values())):
        return   # 解析中なら次の回に(1本ずつ)
    used = set(c.get("skip", []))   # 削除した結果の動画も「使用済み」
    for jid in os.listdir(RUNS) if os.path.isdir(RUNS) else []:
        j = read_json(os.path.join(RUNS, jid, "job.json")) or {}
        if j.get("paths") and "sig" not in j and all(map(os.path.isfile, j["paths"])):   # 前の版の結果に目印を足す
            j["sig"] = sorted(set().union(*map(vkeys, j["paths"]))); write_json(os.path.join(RUNS, jid, "job.json"), j, indent=1)
        used.update(os.path.normcase(os.path.abspath(x)) for x in j.get("paths", [])); used.update(j.get("sig", []))
    lv = list_videos()
    for folder in lv.get("folders", []):
        if not folder.get("date"): continue
        for it in folder["items"]:
            # まだ使っていない動画があるイニングだけ(「5回_2」を後から置いたら、そのイニングを全部の動画で解析し直す)
            if not it["inning_no"] or all(vkeys(x) & used for x in it["paths"]): continue
            try:
                st = [os.stat(x) for x in it["paths"]]
            except OSError:
                continue
            sizes = [(x.st_size, x.st_mtime) for x in st]
            new = [x for x, y in zip(st, it["paths"]) if not vkeys(y) & used]
            if max(max(x.st_mtime, x.st_ctime) for x in new) < c.get("since", 0): continue
            if [AUTO_SEEN.get(x) for x in it["paths"]] != sizes:   # 大きさと更新時刻が変わらなくなるまで待つ(コピー中)
                AUTO_SEEN.update(zip(it["paths"], sizes)); continue
            try:   # コピー中のファイルは書き込みで開けない
                for x in it["paths"]: open(x, "ab").close()
            except OSError:
                continue
            start_job(auto_params(folder, it))
            return


def auto_loop():
    while True:
        time.sleep(30)
        try:
            auto_tick()
        except Exception as e:
            print("自動解析:", e, flush=True)


# ---------- ほかのソフトの記録 ----------
REC_PATH = os.path.join(DATA, "records.json")


def all_records():
    r = read_json(REC_PATH)
    return (r.get("innings") if isinstance(r, dict) else None) or []


def job_folder(job):
    return os.path.basename(os.path.dirname((job.get("paths") or [""])[0]))


def records_of(job, recs=None):
    return exchange.find_records(all_records() if recs is None else recs, job.get("date", ""), job.get("inning", ""), job_folder(job), job.get("pitcher") or "")


def records_brief():
    """読み込んだ記録を、試合ごとにまとめた一覧(新しい順)"""
    out = {}
    for x in all_records():
        g = out.setdefault((x["date"], x["game"]), {"date": x["date"], "game": x["game"], "innings": 0, "pitches": 0})
        g["innings"] += 1; g["pitches"] += len(x["rows"])
    return [out[k] for k in sorted(out, reverse=True)]


# ---------- 解析ジョブ ----------
def start_job(p):
    paths = p["paths"]
    for x in paths:
        if not inside(x, CFG["videos"]) or not os.path.isfile(x):
            raise ValueError("動画フォルダの外のファイルは指定できません")
    expected = str(p.get("expected", "")).strip()
    if p.get("source") == "count" and expected and not expected.isdigit():
        raise ValueError("球数は整数で入れてください")
    jid = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]
    out = os.path.join(RUNS, jid)
    os.makedirs(out)
    cmd = [*analyze_cmd(), *paths, "--out", out]
    if p.get("date"): cmd += ["--date", p["date"]]
    if p.get("inning"): cmd += ["--inning", p["inning"]]
    if p.get("source") == "count" and expected:
        cmd += ["--expected", expected]
    if p.get("device") in ("cpu", "dml"): cmd += ["--device", p["device"]]
    if p.get("rotate") in ("cw", "ccw", "none"): cmd += ["--rotate", p["rotate"]]
    write_json(os.path.join(out, "job.json"), {**p, "id": jid, "created": time.time(), "cmd": cmd, "sig": sorted(set().union(*map(vkeys, paths)))}, indent=1)
    log = open(os.path.join(out, "log.txt"), "w", encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=DATA, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    JOBS[jid] = {"proc": proc}
    threading.Thread(target=lambda: (proc.wait(), log.close()), daemon=True).start()
    return jid


def read_log(path):
    """解析の記録。前の exe 版で Shift_JIS で書かれたものも読めるように"""
    import codecs
    b = open(path, "rb").read()
    try:
        return codecs.getincrementaldecoder("utf-8")().decode(b)   # 書いている途中で、最後の文字が切れていてもよい
    except UnicodeDecodeError:
        return b.decode("cp932", errors="replace")


def job_state(jid):
    out = os.path.join(RUNS, jid)
    if not os.path.isdir(out):
        return None
    st = {"id": jid}
    st["job"] = read_json(os.path.join(out, "job.json")) or {}
    lp = os.path.join(out, "log.txt")
    lines = read_log(lp).replace("\x00", "").splitlines() if os.path.exists(lp) else []
    st["log"] = [l for l in lines if not l.startswith("load ") and "onnxruntime" not in l][-60:]
    st["result"] = read_json(os.path.join(out, "result.json"))
    st["review"] = read_json(os.path.join(out, "review.json"))
    st["records"] = records_of(st["job"])
    j = JOBS.get(jid)
    if j and j["proc"].poll() is None:
        st["status"] = "running"
    elif st["result"]:
        st["status"] = "done"
    elif j:
        st["status"] = "failed"
    else:
        st["status"] = "failed" if lines else "unknown"
    return st


LIST_CACHE = {}   # run → (ファイルの更新時刻, 一覧に要る中身)


def run_brief(jid):
    """結果一覧に要るところだけ(大きい result.json と log.txt は、変わったときだけ読む)"""
    out = os.path.join(RUNS, jid)
    if not os.path.isdir(out):
        return None
    def mt(n):
        try:
            x = os.stat(os.path.join(out, n)); return (x.st_mtime_ns, x.st_size)
        except OSError:
            return None
    key = tuple(mt(n) for n in ("job.json", "result.json", "review.json", "log.txt"))
    hit = LIST_CACHE.get(jid)
    if not hit or hit[0] != key:
        r = read_json(os.path.join(out, "result.json"))
        rv = read_json(os.path.join(out, "review.json")) or {} if key[2] else {}
        n = sum(1 for p in rv.get("pitches", (r or {}).get("pitches", [])) if not p.get("del"))
        hit = (key, {"job": read_json(os.path.join(out, "job.json")) or {}, "n": n,
                     "result": {"summary": r.get("summary", ""), "match": r.get("match")} if r else None,
                     "review": bool(key[2]), "log": bool(key[3] and key[3][1])})
        LIST_CACHE[jid] = hit
    b = hit[1]
    st = {"id": jid, "job": b["job"], "result": b["result"], "review": b["review"], "n": b["n"]}
    j = JOBS.get(jid)
    if j and j["proc"].poll() is None:
        st["status"] = "running"
    elif st["result"]:
        st["status"] = "done"
    else:
        st["status"] = "failed" if (j or b["log"]) else "unknown"
    return st


def list_runs():
    out = []
    if not os.path.isdir(RUNS):
        return out
    recs = all_records()
    for jid in sorted(os.listdir(RUNS), reverse=True):
        st = run_brief(jid)
        if not st:
            continue
        j, r = st["job"], st["result"] or {}
        rec = len(records_of(j, recs)) if recs and r else 0
        if rec: r = {"summary": f"検出{st['n']}球/記録{rec}球", "match": rec == st["n"]}
        out.append({"id": jid, "status": st["status"], "date": j.get("date", ""), "inning": j.get("inning", ""),
                    "files": [os.path.basename(x) for x in j.get("paths", [])], "summary": r.get("summary", ""),
                    "match": r.get("match"), "reviewed": bool(st["review"]), "auto": bool(j.get("auto")),
                    "pitcher": j.get("pitcher") or "", "stopped": bool(j.get("stopped")),
                    "folder": job_folder(j)})
    return out


GUN_CACHE = {}   # run → (ファイルの更新時刻, ガンの比)


def gun_ratios(jid):
    """確認画面で入れたガンの球速 ÷ 軌跡から求めた球速。端まで取れた球だけ。
    軌跡からの球速は手を離れてから本塁までの平均なので、リリース直後を測るガンより低く出る。その差を合わせるのに使う"""
    out = os.path.join(RUNS, jid)
    def mt(n):
        try:
            x = os.stat(os.path.join(out, n)); return (x.st_mtime_ns, x.st_size)
        except OSError:
            return None
    key = (mt("result.json"), mt("review.json"))
    hit = GUN_CACHE.get(jid)
    if hit and hit[0] == key:
        return hit[1]
    rs = []
    if key[1]:
        res = read_json(os.path.join(out, "result.json")) or {}
        T = {f"{p.get('name')}|{float(p['t']):.2f}": p.get("track") for p in res.get("pitches", [])}
        for p in (read_json(os.path.join(out, "review.json")) or {}).get("pitches", []):
            try:
                g = float(p.get("r_gun") or 0)
            except (TypeError, ValueError):
                continue
            tr = T.get(f"{p.get('name')}|{float(p.get('t', 0)):.2f}")
            if p.get("del") or not 60 <= g <= 170 or not tr or tr.get("part") or not tr.get("kmh"):
                continue
            if 0.8 < g / tr["kmh"] < 1.4:
                rs.append(round(g / tr["kmh"], 4))
    GUN_CACHE[jid] = (key, rs)
    return rs


def gun_groups():
    """{run: (試合, ガンの比)}。ガンを入れた球がある run だけ。試合は日付と動画のフォルダで分ける"""
    out = {}
    for r in list_runs():
        if r["status"] == "done":
            rs = gun_ratios(r["id"])
            if rs:
                out[r["id"]] = ((r["date"], r["folder"]), rs)
    return out


def game_of(jid):
    return next(((r["date"], r["folder"]) for r in list_runs() if r["id"] == jid), None)


def gun_of(jid, G):
    """確認画面に渡す、ほかの run のガンの比 {"game": 同じ試合, "all": 全部}"""
    me = game_of(jid)
    return {"game": [x for j, (k, rs) in G.items() if j != jid and k == me for x in rs],
            "all": [x for j, (k, rs) in G.items() if j != jid for x in rs]}


def speed_fix(jid, G):
    """軌跡からの球速に掛ける数。同じ試合にガンの記録があればその比の中央値、なければほかの試合の記録、どこにもなければ 1"""
    import statistics
    me = G[jid][0] if jid in G else game_of(jid)
    same = [x for k, rs in G.values() if k == me for x in rs]
    every = [x for _, rs in G.values() for x in rs]
    return statistics.median(same) if same else statistics.median(every) if every else 1.0


def inning_key(s):
    """'5回裏' → (5, '裏')。表と、表裏のない「5回」は同じイニングとみなして (5, '')"""
    m = re.match(r"(\d+)回?([表裏]?)", s or "")
    return (int(m[1]), "裏" if m[2] == "裏" else "") if m else (0, s or "")


def game_mech(date):
    """その日の試合の各イニングについて、1球ごとの投球動作・球速・球種(確認画面で入れたもの)"""
    out, seen = [], {}
    # 同じイニングを何度か解析したときは、確認済みのもの → 新しいもの を1つだけ使う
    runs = [r for r in list_runs() if r["date"] == date and r["status"] == "done"]
    for r in sorted(runs, key=lambda r: (not r["reviewed"], -(r.get("created") or 0))):
        ik = (*inning_key(r["inning"]), r["folder"])   # 同じ日の2試合は、動画のフォルダで分ける
        if ik in seen: continue
        seen[ik] = r
    G = gun_groups()
    for r in seen.values():
        st = job_state(r["id"]); fx = speed_fix(r["id"], G)
        res, rv = st["result"] or {}, st["review"] or {}
        rvp = {f"{p.get('name')}|{float(p.get('t', 0)):.2f}": p for p in rv.get("pitches", [])}
        ps = []
        for i, p in enumerate(res.get("pitches", [])):
            q = rvp.get(f"{p.get('name')}|{float(p['t']):.2f}", {})
            if q.get("del"): continue
            m = p.get("mech") or {}
            ps.append({"i": i + 1, "key": f"{p.get('name')}|{float(p['t']):.2f}", "type": q.get("type") or "", "kmh": round((p.get("track") or {}).get("kmh") * fx) if (p.get("track") or {}).get("kmh") else None,
                       **({k: m.get(k) for k in ("top_h", "rel_h", "elb_p", "stride", "lift", "tilt", "t_plant")} if m.get("conf", 0) >= 0.5 else {})})
        out.append({"id": r["id"], "cam": cam_of(res), "inning": r["inning"], "pitcher": r["pitcher"], "folder": r["folder"], "pitches": ps})
    out.sort(key=lambda x: (x["folder"], inning_key(x["inning"])))
    return out


# 全試合の1球ごとの表(R や Excel で読む用)。列名は英数字、空欄は「分からない」。各列の意味は docs/EXPORT.md
EXPORT_COLS = ["date", "game", "inning", "half", "pitcher", "batter", "bat_side", "pitch_no", "pitch_type",
               "zone_row", "zone_col", "in_zone", "result", "note", "kmh", "kmh_track", "speed_fix", "gun_kmh", "track", "drop",
               "hand_top", "hand_release", "elbow", "stride", "reviewed", "record_src", "run_id", "video", "time"]


def export_rows():
    """解析の終わったイニングを全部、1球1行に。同じイニングを何度か解析したときは、確認済み → 新しいもの を1つだけ"""
    import pitchtype
    seen = {}
    for r in sorted((r for r in list_runs() if r["status"] == "done"), key=lambda r: (not r["reviewed"], -(r.get("created") or 0))):
        seen.setdefault((r["date"], r["folder"], *inning_key(r["inning"])), r)
    G = gun_groups()
    tf = lambda b: "TRUE" if b else "FALSE"
    rows = []
    for r in sorted(seen.values(), key=lambda r: (r["date"], r["folder"], inning_key(r["inning"]))):
        st = job_state(r["id"]) or {}
        res, rv, recs = st.get("result") or {}, st.get("review") or {}, st.get("records") or []
        src = {pitchtype.key(p): p for p in res.get("pitches", [])}
        feats, fx = pitchtype.run_features(res), speed_fix(r["id"], G)
        throws = rv.get("throws") or (st.get("job") or {}).get("throws")
        ps = [p for p in (rv.get("pitches") if rv.get("pitches") is not None else res.get("pitches", [])) if not p.get("del")]
        if len(recs) != len(ps): recs = []   # 球数がずれている回は、どの球の記録か決められないので空のまま
        n, h = inning_key(r["inning"])
        bat = None
        for i, p in enumerate(ps):
            k = pitchtype.key(p); q = src.get(k, {}); t = q.get("track") or {}; mc = q.get("mech") or {}
            rec = recs[i] if i < len(recs) else {}
            bat = p.get("bat") or bat
            side = p.get("bat") or rec.get("side") or bat
            if side == "両": side = {"右": "左", "左": "右"}.get(throws)
            cell = p.get("cell") if p.get("cell") is not None else rec.get("cell")
            cr, cc = (cell // 5 + 1, cell % 5 + 1) if isinstance(cell, int) else ("", "")
            f, ok = feats.get(k), mc.get("conf", 0) >= 0.5
            rows.append({
                "date": (exchange.parse_date(r["date"]) or r["date"] or "").replace("/", "-"), "game": r["folder"],
                "inning": n or "", "half": {"裏": "bottom"}.get(h, "top" if "表" in (r["inning"] or "") else ""),
                "pitcher": rec.get("pitcher") or r["pitcher"], "batter": rec.get("batter", ""), "bat_side": {"右": "R", "左": "L"}.get(side or "", ""),
                "pitch_no": i + 1, "pitch_type": p.get("type") or rec.get("type", ""),
                "zone_row": cr, "zone_col": cc, "in_zone": tf(2 <= cr <= 4 and 2 <= cc <= 4) if cr else "",
                "result": rec.get("result", ""), "note": rec.get("note", ""),
                "kmh": round(t["kmh"] * fx) if t.get("kmh") else "", "kmh_track": t.get("kmh") or "", "speed_fix": round(fx, 3),
                "gun_kmh": p.get("r_gun") or "", "track": ("part" if t.get("part") else "full") if t.get("kmh") else "",
                "drop": round(f[1] * 100, 1) if f else "",
                "hand_top": mc.get("top_h", "") if ok else "", "hand_release": mc.get("rel_h", "") if ok else "",
                "elbow": mc.get("elb_p", "") if ok else "", "stride": mc.get("stride", "") if ok else "",
                "reviewed": tf(r["reviewed"]), "record_src": "records" if rec else "", "run_id": r["id"], "video": p.get("name"), "time": p.get("t")})
    return rows


def export_csv():
    import csv, io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=EXPORT_COLS, lineterminator="\r\n")
    w.writeheader(); rows = export_rows(); w.writerows(rows)
    return {"csv": "\ufeff" + buf.getvalue(), "n": len(rows), "name": f"pitchcut_all_{time.strftime('%Y%m%d')}.csv"}


# ---------- 投手の骨格(映像に重ねる・2球を比べる)。前の結果には、画面で使うときに後から足す ----------
POSE = {"run": None, "done": 0, "total": 0}   # いま測っている結果と進み具合(重いので1つずつ)
POSE_LOCK = threading.Lock()


def pose_state(jid):
    """{"pitches": 骨格, "missing": まだ測っていない球の数, "busy", "done", "total"}"""
    import poses
    out = os.path.join(RUNS, jid); me = POSE["run"] == jid
    return {"pitches": poses.load(out), "missing": len(poses.missing(out)), "busy": me, "other": bool(POSE["run"]) and not me,
            "done": POSE["done"] if me else 0, "total": POSE["total"] if me else 0}


def pose_start(jid):
    """まだの球を裏で測る。ほかの結果を測っている間は False"""
    with POSE_LOCK:
        if POSE["run"]: return POSE["run"] == jid
        POSE.update(run=jid, done=0, total=0)
    def work():
        try:
            import poses
            poses.run(os.path.join(RUNS, jid), tell=lambda a, b: POSE.update(done=a, total=b))
        except Exception as e:
            print("骨格:", e, flush=True)
        finally:
            POSE["run"] = None
    threading.Thread(target=work, daemon=True).start()
    return True


@functools.lru_cache(maxsize=512)
def frame_size(path, rotate):
    import balltrack
    try:
        w, h, _ = balltrack.probe(path)
    except Exception:
        return None
    return (h, w) if rotate in ("ccw", "cw") else (w, h)


def cam_of(res):
    """投手の写り方 [横の位置 ÷ 画面の幅, 胴の長さ ÷ 画面の高さ]。イニングの間にカメラが動いたかを見る。分からなければ None"""
    import balltrack
    v = (res.get("videos") or [{}])[0]
    ms = [m for m in balltrack.mounds_of(v) or [] if m and m.get("torso")]
    s = ms and os.path.exists(v.get("path", "")) and frame_size(v["path"], v.get("rotate"))
    if not s: return None
    m = sorted(ms, key=lambda m: m["torso"])[len(ms) // 2]
    return [round(m["x"] / s[0], 3), round(m["torso"] / s[1], 4)]


def inside(path, root):
    try:
        return os.path.commonpath([os.path.realpath(path), os.path.realpath(root)]) == os.path.realpath(root)
    except ValueError:
        return False


# ---------- HTTP ----------
def type_suggest(jid, st):
    """球ごとの球速・曲がりと球種の候補(同じ投手で球種を入れた球から学ぶ)"""
    try:
        import pitchtype
        feats = pitchtype.run_features(st["result"])
        pit = (st.get("job") or {}).get("pitcher") or ""
        out = pitchtype.suggest(pitchtype.examples(RUNS, pit), feats, jid)
        for k, row in pitchtype.suggest_rows(pitchtype.height_examples(RUNS, pit), st["result"], jid).items():
            out.setdefault(k, {})["row"] = row
        return out
    except Exception as e:
        print("球種の候補:", e, flush=True)
        return {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def host_ok(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.host_ok():
            return self.send_json({"error": "forbidden"}, 403)
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        try:
            if u.path in ("/", "/index.html"):
                return self.send_file(os.path.join(HERE, "app", "index.html"), "text/html; charset=utf-8")
            if re.fullmatch(r"/fonts/[A-Za-z0-9_-]+\.ttf", u.path):   # 同梱のフォント(Roboto Condensed・Fira Mono、OFL)
                return self.send_file(os.path.join(HERE, "app", "fonts", u.path.rsplit("/", 1)[1]), "font/ttf")
            if u.path == "/api/videos":
                return self.send_json(list_videos())
            if u.path == "/api/sheets":
                import sheets
                return self.send_json(sheets.load())
            if u.path == "/api/sheets/script":   # スプレッドシートに貼る受け口のコード
                with open(os.path.join(HERE, "sheets", "pitchcut_receiver.gs"), encoding="utf-8") as f:
                    return self.send_json({"code": f.read()})
            if u.path == "/api/hello":   # 2つ目の起動が、同じアプリかどうかを確かめる
                return self.send_json({"app": EDITION, "window": UI[0]})
            if u.path == "/api/runs":
                return self.send_json(list_runs())
            if u.path == "/api/auto":
                return self.send_json(auto_cfg())
            if u.path == "/api/records":
                return self.send_json(records_brief())
            if u.path == "/api/game":
                return self.send_json(game_mech(q["date"]))
            if u.path == "/api/export":   # 全試合の1球ごとの表
                return self.send_json(export_csv())
            m = re.match(r"^/api/runs/([\w]+)/export$", u.path)   # 外向けの形(docs/FORMAT.md)
            if m:
                st = job_state(m.group(1))
                if not st or st["status"] != "done": return self.send_json({"error": "not found"}, 404)
                return self.send_json(exchange.export_inning(st, job_folder(st["job"]), st["records"]))
            m = re.match(r"^/api/runs/([\w]+)/pose$", u.path)
            if m:
                return self.send_json(pose_state(m.group(1)))
            m = re.match(r"^/api/runs/([\w]+)/clips$", u.path)
            if m:
                import clips
                return self.send_json(clips.STATE.get(m.group(1)) or {"busy": False})
            m = re.match(r"^/api/runs/([\w]+)$", u.path)
            if m:
                st = job_state(m.group(1))
                if st and st["status"] == "done":
                    st["suggest"] = type_suggest(m.group(1), st)
                    st["gun"] = gun_of(m.group(1), gun_groups())
                return self.send_json(st) if st else self.send_json({"error": "not found"}, 404)
            if u.path == "/video":
                p = q.get("path", "")
                if not (inside(p, CFG["videos"]) and os.path.isfile(p)):
                    return self.send_json({"error": "forbidden"}, 403)
                return self.send_file(p, "video/quicktime" if p.lower().endswith(".mov") else "video/mp4")
            m = re.match(r"^/runs/([\w]+)/(p\d{3}\.png|proxy_\d+\.mp4)$", u.path)
            if m:
                return self.send_file(os.path.join(RUNS, m.group(1), m.group(2)),
                                      "video/mp4" if m.group(2).endswith(".mp4") else "image/png")
            self.send_json({"error": "not found"}, 404)
        except (ConnectionError, BrokenPipeError):
            pass
        except Exception as e:  # 画面にエラーを出す
            self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        ACTIVE[0] += 1   # 閉じるときに、届いている保存を書き終えるまで待つため
        try:
            self.handle_post()
        finally:
            ACTIVE[0] -= 1

    def handle_post(self):
        u = urllib.parse.urlparse(self.path)
        if not self.host_ok() or self.headers.get("Origin") not in (None, f"http://127.0.0.1:{self.server.server_port}",
                                              f"http://localhost:{self.server.server_port}"):
            return self.send_json({"error": "forbidden"}, 403)
        try:
            if u.path == "/api/run":
                return self.send_json({"id": start_job(self.body())})
            if u.path == "/api/sheets/config":   # スプレッドシート連携の設定(つながるか試してから保存)
                import sheets
                p = self.body(); cfg = {**sheets.load(), **{k: (p.get(k) or "").strip() for k in ("url", "token", "sheet") if k in p}}
                res = sheets.ping(cfg.get("url"), cfg.get("token"))
                if cfg.get("sheet") and cfg["sheet"] not in res["sheets"]:
                    cfg["sheet"] = ""
                sheets.save(cfg)
                return self.send_json({**cfg, "title": res.get("title"), "sheets": res.get("sheets", [])})
            if u.path == "/api/sheets/send":   # {rows: [{key, values}], header}
                import sheets
                p = self.body()
                if not p.get("rows"):
                    return self.send_json({"error": "送れる球がありません"}, 400)
                return self.send_json({**sheets.send(p["rows"], header=p.get("header"), scopes=p.get("scopes")), "n": len(p["rows"])})
            if u.path == "/api/show":
                return self.send_json({"ok": show_window()})
            if u.path == "/api/auto":
                c = auto_cfg(); on = bool(self.body().get("on"))
                if on and not c.get("on"): c["since"] = time.time()   # 入れ直したら、その時から後に置いた動画だけ
                c["on"] = on; write_json(AUTO_PATH, c)
                return self.send_json(c)
            if u.path == "/api/records/import":   # {data: CSV の中身(base64)}
                import base64
                new, warn = exchange.parse_records(base64.b64decode(self.body().get("data") or ""))
                with FILES: write_json(REC_PATH, {"version": 1, "innings": exchange.merge_records(all_records(), new)}, indent=1)
                return self.send_json({"innings": len(new), "pitches": sum(len(x["rows"]) for x in new), "warn": warn, "records": records_brief()})
            if u.path == "/api/records/delete":
                p = self.body()
                with FILES: write_json(REC_PATH, {"version": 1, "innings": [x for x in all_records() if (x["date"], x["game"]) != (p.get("date"), p.get("game"))]}, indent=1)
                return self.send_json({"records": records_brief()})
            if u.path == "/api/pickfolder":
                d = pick_folder()
                if d:
                    CFG["videos"] = d
                    save_config()
                return self.send_json({"root": CFG["videos"], "changed": bool(d)})
            if u.path == "/api/savecsv":
                if not WINDOW:
                    return self.send_json({"saved": False})   # ブラウザではダウンロードで保存する
                import webview
                p = self.body()
                r = WINDOW.create_file_dialog(webview.SAVE_DIALOG, directory=os.path.expanduser("~/Documents"),
                                              save_filename=p.get("name") or "pitchcut.csv",
                                              file_types=("JSON (*.json)",) if str(p.get("name")).endswith(".json") else ("CSV (*.csv)",))
                path = r if isinstance(r, str) else (r[0] if r else None)
                if not path:
                    return self.send_json({"saved": False, "cancel": True})
                try:
                    with open(path, "w", encoding="utf-8", newline="") as f:
                        f.write(p.get("csv", ""))
                except PermissionError:
                    raise ValueError("保存できませんでした。同じ名前のファイルを Excel などで開いていれば、閉じてからもう一度保存してください")
                return self.send_json({"saved": True, "path": path})
            m = re.match(r"^/api/runs/([\w]+)/review$", u.path)
            if m and os.path.isdir(os.path.join(RUNS, m.group(1))):
                rv = self.body(); path = os.path.join(RUNS, m.group(1), "review.json")
                with FILES:
                    old = read_json(path) or {}; n = old.get("rev", 0)
                    # 別の窓で先に保存された入力を、古い内容で上書きしない(同じ画面からの送り直しは通す)
                    ok = rv.get("rev", n) == n or (rv.get("by") and rv.get("by") == old.get("by"))
                    if ok:
                        rv.update(rev=n + 1, saved=time.time())
                        write_json(path, rv, indent=1)
                if not ok:
                    return self.send_json({"error": "この結果は、別の窓で先に変更されています", "conflict": True}, 409)
                return self.send_json({"ok": True, "rev": n + 1})
            m = re.match(r"^/api/runs/([\w]+)/job$", u.path)
            if m and os.path.isdir(os.path.join(RUNS, m.group(1))):   # 投手の名前とイニングを後から直す
                p = self.body(); jp = os.path.join(RUNS, m.group(1), "job.json")
                inn = str(p.get("inning") or "").strip().translate(ZEN)
                if not re.fullmatch(r"\d{1,2}回[表裏]?", inn):
                    raise ValueError("イニングは「5回表」のように入れてください")
                with FILES:
                    write_json(jp, {**(read_json(jp) or {}), "inning": inn, "pitcher": str(p.get("pitcher") or "").strip()}, indent=1)
                return self.send_json({"ok": True, "inning": inn})
            m = re.match(r"^/api/runs/([\w]+)/pose$", u.path)
            if m and os.path.isdir(os.path.join(RUNS, m.group(1))):
                return self.send_json({"busy": pose_start(m.group(1))})
            m = re.match(r"^/api/runs/([\w]+)/clips$", u.path)
            if m:   # 投球だけの動画を書き出す。{items: [{name, t, start, label}], one, title} か {stop}
                import clips
                jid = m.group(1); p = self.body()
                if p.get("stop"):
                    clips.stop(jid); return self.send_json(clips.STATE.get(jid) or {"busy": False})
                res = read_json(os.path.join(RUNS, jid, "result.json"))
                if not res:
                    return self.send_json({"error": "not found"}, 404)
                return self.send_json(clips.start(jid, os.path.join(RUNS, jid), res.get("videos", []), p.get("items") or [],
                                                  bool(p.get("one")), p.get("title"), os.startfile))
            m = re.match(r"^/api/runs/([\w]+)/delete$", u.path)
            if m and os.path.isdir(os.path.join(RUNS, m.group(1))):
                j = JOBS.get(m.group(1))
                if j and j["proc"].poll() is None:
                    return self.send_json({"error": "解析中の結果は削除できません"}, 400)
                import shutil
                job = read_json(os.path.join(RUNS, m.group(1), "job.json")) or {}
                gone = {os.path.normcase(os.path.abspath(x)) for x in job.get("paths", [])} | set(job.get("sig", []))
                trash = os.path.join(DATA, "deleting_" + m.group(1))
                try:   # 先に名前を変える。使用中のファイルがあれば何も消さずに終わる
                    with FILES: patient(lambda: os.rename(os.path.join(RUNS, m.group(1)), trash))
                except PermissionError:
                    raise ValueError("この結果の動画を別の窓などで開いているので、削除できません。閉じてからもう一度押してください")
                if gone:   # 消した結果の動画は、自動解析で作り直さない(容量を空けるために消すことがあるので)
                    c = auto_cfg(); c["skip"] = sorted(set(c.get("skip", [])) | gone)
                    write_json(AUTO_PATH, c)
                shutil.rmtree(trash, ignore_errors=True)
                JOBS.pop(m.group(1), None)
                return self.send_json({"ok": True})
            m = re.match(r"^/api/runs/([\w]+)/stop$", u.path)
            if m and m.group(1) in JOBS:
                jp = os.path.join(RUNS, m.group(1), "job.json")
                if JOBS[m.group(1)]["proc"].poll() is None:
                    write_json(jp, {**(read_json(jp) or {}), "stopped": True}, indent=1)
                kill_tree(JOBS[m.group(1)]["proc"])
                return self.send_json({"ok": True})
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e) if isinstance(e, (RuntimeError, ValueError)) else f"{type(e).__name__}: {e}"}, 400)

    def send_file(self, path, ctype):
        if not os.path.isfile(path):
            return self.send_json({"error": "not found"}, 404)
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                if m.group(1):
                    start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else size - 1
                elif m.group(2):
                    start = max(size - int(m.group(2)), 0)
            end = min(end, size - 1)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                b = f.read(min(1 << 20, left))
                if not b:
                    break
                self.wfile.write(b)
                left -= len(b)


def running_jobs():
    return [j for j in JOBS.values() if j["proc"].poll() is None]


class Srv(ThreadingHTTPServer):
    allow_reuse_address = False   # Windows では True だと2つ目の起動も同じポートを開けてしまう


def ask(port, path, body=None, timeout=3):
    """もう起動している pitchcut に尋ねる。返事がなければ {}"""
    import urllib.request
    try:
        r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode())
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=timeout) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:   # 別のソフトが変な返事をしたときも
        return {}


def listen(port):
    """(サーバー, ポート)。もう起動していれば (None, ポート)。ポートをほかのソフトが使っていれば、次の番号を使う"""
    for p in range(port, port + 10):
        try:
            return Srv(("127.0.0.1", p), H), p
        except OSError:
            if ask(p, "/api/hello").get("app") == EDITION: return None, p
    raise SystemExit(f"ポート {port}〜{port + 9} がどれも使えません。--port で別の番号を指定してください")


def show_window():
    """開いているウィンドウを前に出す(2つ目の起動から呼ばれる)。起動の途中なら少し待つ"""
    import ctypes
    for _ in range(50):
        if not UI[0]: return False
        try:
            h = WINDOW.native.Handle.ToInt64()
            u = ctypes.windll.user32
            u.IsIconic.argtypes = u.SetForegroundWindow.argtypes = [ctypes.c_void_p]; u.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
            if u.IsIconic(h): u.ShowWindow(h, 9)
            u.SetForegroundWindow(h)
            return True
        except AttributeError:   # まだ作っている途中
            time.sleep(0.2)
    return False


def already_running(port, a):
    """もう起動している方の画面を出す。窓を2つにしない"""
    url = f"http://127.0.0.1:{port}/"
    print("pitchcut はもう起動しています。その画面を開きます。", flush=True)
    if a.no_browser: return
    if not a.browser and ask(port, "/api/hello").get("window"):
        try:
            import ctypes
            ctypes.windll.user32.AllowSetForegroundWindow(-1)   # 前に出てよいと相手に許す
        except Exception:
            pass
        if ask(port, "/api/show", {}, timeout=15).get("ok"): return
    webbrowser.open(url)


def open_window(url):
    """専用ウィンドウで開く。閉じたら終了。pywebview / WebView2 が無ければ False"""
    global WINDOW
    import clips
    try:
        import webview
    except ImportError:
        return False
    WINDOW = webview.create_window("PITCHCUT", url, width=1440, height=900, min_size=(1100, 700), maximized=True,
                                   background_color="#FFFFFF")

    def closing():
        if running_jobs() and not WINDOW.create_confirmation_dialog("pitchcut", "解析中です。終了すると解析は中止されます。終了しますか?"):
            return False
        if clips.busy() and not WINDOW.create_confirmation_dialog("pitchcut", "動画を書き出しています。終了すると書き出しは中止されます。終了しますか?"):
            return False
        return True
    WINDOW.events.closing += closing
    try:
        webview.start(private_mode=False, storage_path=os.path.join(DATA, "webview"))
    except Exception:
        WINDOW = None
        return False
    t = time.time()
    while ACTIVE[0] and time.time() - t < 5:   # 閉じる直前に送られた保存を書き終えてから終わる
        time.sleep(0.05)
    for j in running_jobs():
        kill_tree(j["proc"])
    clips.stop_all()
    return True


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--analyze":   # exe 版の解析プロセス
        for s in (sys.stdout, sys.stderr):   # exe 版は環境変数の PYTHONIOENCODING が効かず、ダブルクリックで起動すると記録が Shift_JIS になって画面で化ける
            if s and hasattr(s, "reconfigure"): s.reconfigure(encoding="utf-8", errors="replace")
        use_bundled_ffmpeg()
        import pitchcut
        return pitchcut.main(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", help="動画フォルダ(この下の試合ごとのフォルダを一覧にする)。省略時は前回のフォルダ")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--browser", action="store_true", help="専用ウィンドウではなく、いつものブラウザで開く")
    ap.add_argument("--ball", choices=["1", "2"], help="ボールを探す AI。1: 小さくて速い(既定) 2: 大きくて重い")
    ap.add_argument("--no-browser", action="store_true", help="画面を開かずにサーバーだけ動かす")
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    load_config()
    if a.videos:
        CFG["videos"] = os.path.abspath(a.videos)
        save_config()
    if a.ball: os.environ["PITCHCUT_BALL"] = a.ball   # 解析は別プロセスなので、環境変数で渡す
    use_bundled_ffmpeg()
    UI[0] = not (a.browser or a.no_browser)
    srv, a.port = listen(a.port)
    if not srv:
        return already_running(a.port, a)
    threading.Thread(target=auto_loop, daemon=True).start()
    url = f"http://127.0.0.1:{a.port}/"
    print(f"pitchcut: {url}  (動画フォルダ: {CFG['videos']})", flush=True)
    if not (a.browser or a.no_browser):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        if open_window(url):
            return
        UI[0] = False
        print("専用ウィンドウを開けなかったので、ブラウザで開きます。", flush=True)
        webbrowser.open(url)
        srv_thread_wait()
        return
    if not a.no_browser:
        webbrowser.open(url)
    print("この窓を閉じると終了します。", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def srv_thread_wait():
    print("この窓を閉じると終了します。", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
