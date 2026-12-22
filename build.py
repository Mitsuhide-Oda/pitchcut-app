"""exe 版を作る: モデルと FFmpeg(LGPL 版)を手元にそろえてから PyInstaller を呼び、dist/pitchcut-windows.zip を作る。

  python build.py
"""
import hashlib, importlib.metadata, io, json, os, re, shutil, subprocess, sys, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
FFMPEG = os.path.join(HERE, "ffmpeg")
MODEL_URLS = [
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
]
FFMPEG_REL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
FFMPEG_FALLBACK = "ffmpeg-n8.1-latest-win64-lgpl-shared-8.1.zip"


def ffmpeg_asset():
    """BtbN の latest にある、いちばん新しいリリース版(nX.Y)の Windows 64bit・LGPL・shared の zip の名前"""
    try:
        with urllib.request.urlopen("https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/tags/latest", timeout=30) as r:
            names = [a["name"] for a in json.load(r)["assets"]]
        hits = [(tuple(map(int, m.groups())), n) for n in names
                for m in [re.fullmatch(r"ffmpeg-n(\d+)\.(\d+)-latest-win64-lgpl-shared-\d+\.\d+\.zip", n)] if m]
        if hits:
            return max(hits)[1]
    except Exception as e:
        print("FFmpeg の一覧を取れなかったので、決まった名前で試します:", e, flush=True)
    return FFMPEG_FALLBACK


def fetch(url):
    print("ダウンロード:", url, flush=True)
    with urllib.request.urlopen(url) as r:
        return r.read()


def get_models():
    sys.path.insert(0, HERE)
    import pitchcut
    os.makedirs(MODELS, exist_ok=True)
    cache = os.path.join(os.path.expanduser("~/.cache/rtmlib/hub/checkpoints"))
    for url, name in zip(MODEL_URLS, (pitchcut.DET_MODEL, pitchcut.POSE_MODEL)):
        dst = os.path.join(MODELS, name)
        if os.path.exists(dst):
            continue
        if os.path.exists(os.path.join(cache, name)):   # rtmlib が前にダウンロードしたものがあれば使う
            shutil.copy(os.path.join(cache, name), dst)
            continue
        with zipfile.ZipFile(io.BytesIO(fetch(url))) as z:
            onnx = [n for n in z.namelist() if n.endswith(".onnx")][0]
            with open(dst, "wb") as f:
                f.write(z.read(onnx))


def get_ffmpeg():
    if os.path.exists(os.path.join(FFMPEG, "ffmpeg.exe")):
        return
    os.makedirs(FFMPEG, exist_ok=True)
    name = ffmpeg_asset()
    data = fetch(FFMPEG_REL + name)
    digest = hashlib.sha256(data).hexdigest()
    sums = fetch(FFMPEG_REL + "checksums.sha256").decode("utf-8", "ignore")   # 配布元のハッシュと照らし合わせる
    want = next((l.split()[0] for l in sums.splitlines() if l.strip().endswith(name)), None)
    if want and want.lower() != digest:
        raise SystemExit(f"FFmpeg のハッシュが配布元の値と合いません: {name}")
    with open(os.path.join(FFMPEG, "SOURCE.txt"), "w", encoding="utf-8") as f:   # どの版を同梱したか
        f.write(f"{FFMPEG_REL}{name}\nsha256 {digest}\nソースコード: https://github.com/BtbN/FFmpeg-Builds と https://ffmpeg.org/download.html\n")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            base = os.path.basename(n)
            if ("/bin/" in n and base.endswith((".exe", ".dll")) and base != "ffplay.exe") or base == "LICENSE.txt":
                with open(os.path.join(FFMPEG, base), "wb") as f:
                    f.write(z.read(n))


def get_gpl():
    """LGPL v3 は GPL v3 を前提にした文書なので、GPL v3 の本文も FFmpeg と一緒に入れる"""
    dst = os.path.join(FFMPEG, "GPL-3.0.txt")
    if not os.path.exists(dst):
        data = fetch("https://www.gnu.org/licenses/gpl-3.0.txt")
        if b"GNU GENERAL PUBLIC LICENSE" not in data:
            raise SystemExit("GPL v3 の本文を取れませんでした")
        with open(dst, "wb") as f:
            f.write(data)


def copy_licenses(dst):
    """入っている Python のパッケージと Python 本体の、ライセンス本文を集める"""
    shutil.rmtree(dst, ignore_errors=True)
    none = []
    for d in importlib.metadata.distributions():
        name = d.metadata["Name"]
        files = [f for f in d.files or [] if re.search(r"licen[cs]e|copying|notice", os.path.basename(str(f)), re.I) and not str(f).endswith((".py", ".pyc"))]
        if not files: none.append(name)
        for f in files:
            to = os.path.join(dst, name, re.sub(r"[\\/]", "_", re.sub(r"^.*?dist-info[\\/](licenses[\\/])?", "", str(f))))
            os.makedirs(os.path.dirname(to), exist_ok=True)
            shutil.copy(d.locate_file(f), to)
    os.makedirs(os.path.join(dst, "Python"), exist_ok=True)
    shutil.copy(os.path.join(sys.base_prefix, "LICENSE.txt"), os.path.join(dst, "Python"))
    print("ライセンス本文のないパッケージ:", none, flush=True)


def main():
    get_models()
    get_ffmpeg()
    get_gpl()
    sep = ";"
    subprocess.check_call([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "pitchcut", "--windowed",
        "--icon", os.path.join("assets", "pitchcut.ico"),
        "--add-data", f"app{sep}app", "--add-data", f"sheets{sep}sheets", "--add-data", f"models{sep}models", "--add-data", f"{os.path.join('assets', 'ball*.onnx')}{sep}assets",
        "--collect-all", "webview",
        "--collect-all", "rtmlib", "--collect-binaries", "onnxruntime",
        "--hidden-import", "pitchcut", "--hidden-import", "pitchtype", "--hidden-import", "exchange", "--hidden-import", "balltrack", "--hidden-import", "ballnet", "--hidden-import", "mechanics", "--hidden-import", "poses", "--hidden-import", "clips",
        "pitchcut_app.py"], cwd=HERE)
    dist = os.path.join(HERE, "dist", "pitchcut")
    shutil.copytree(FFMPEG, os.path.join(dist, "ffmpeg"), dirs_exist_ok=True)
    copy_licenses(os.path.join(dist, "licenses"))
    for f in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy(os.path.join(HERE, f), dist)
    out = os.path.join(HERE, "dist", "pitchcut-windows")
    shutil.make_archive(out, "zip", os.path.join(HERE, "dist"), "pitchcut")
    print("できました:", out + ".zip")


if __name__ == "__main__":
    main()
