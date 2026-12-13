"""exe 版を作る: モデルと FFmpeg(LGPL 版)を手元にそろえてから PyInstaller を呼び、dist/pitchcut-windows.zip を作る。

  python build.py
"""
import io, os, shutil, subprocess, sys, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
FFMPEG = os.path.join(HERE, "ffmpeg")
MODEL_URLS = [
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
]
FFMPEG_URL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-lgpl-shared-8.1.zip"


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
    with zipfile.ZipFile(io.BytesIO(fetch(FFMPEG_URL))) as z:
        for n in z.namelist():
            base = os.path.basename(n)
            if ("/bin/" in n and base.endswith((".exe", ".dll")) and base != "ffplay.exe") or base == "LICENSE.txt":
                with open(os.path.join(FFMPEG, base), "wb") as f:
                    f.write(z.read(n))


def main():
    get_models()
    get_ffmpeg()
    sep = ";"
    subprocess.check_call([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "pitchcut", "--windowed",
        "--icon", os.path.join("assets", "pitchcut.ico"),
        "--add-data", f"app{sep}app", "--add-data", f"models{sep}models",
        "--collect-all", "webview",
        "--collect-all", "rtmlib", "--collect-binaries", "onnxruntime",
        "--hidden-import", "pitchcut", "--hidden-import", "pitchtype", "--hidden-import", "balltrack", "--hidden-import", "mechanics",
        "pitchcut_app.py"], cwd=HERE)
    dist = os.path.join(HERE, "dist", "pitchcut")
    shutil.copytree(FFMPEG, os.path.join(dist, "ffmpeg"), dirs_exist_ok=True)
    for f in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy(os.path.join(HERE, f), dist)
    out = os.path.join(HERE, "dist", "pitchcut-windows")
    shutil.make_archive(out, "zip", os.path.join(HERE, "dist"), "pitchcut")
    print("できました:", out + ".zip")


if __name__ == "__main__":
    main()
