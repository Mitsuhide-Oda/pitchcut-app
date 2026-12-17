# 使っているソフトウェアとモデル

pitchcut 本体は MIT License です。exe 版には、次のソフトウェアとモデルが同梱されています。Python のパッケージと Python 本体のライセンス本文は、exe 版の `licenses\` フォルダに入っています。

| 名前 | 用途 | ライセンス | 入手元 |
|---|---|---|---|
| Python | 実行環境 | PSF License | https://www.python.org/ |
| NumPy | 数値計算 | BSD-3-Clause ほか | https://numpy.org/ |
| SciPy | 捕球音の検出 | BSD-3-Clause | https://scipy.org/ |
| OpenCV (opencv-python-headless) | 画像処理 | Apache-2.0 | https://github.com/opencv/opencv-python |
| ONNX Runtime (onnxruntime-directml) | 骨格推定とボール検出の実行 | MIT | https://github.com/microsoft/onnxruntime |
| rtmlib | 骨格推定の前後処理 | Apache-2.0 | https://github.com/Tau-J/rtmlib |
| RTMPose-s (body7) | 骨格推定モデル | Apache-2.0 | https://github.com/open-mmlab/mmpose |
| YOLOX-tiny (HumanArt) | 人物検出モデル | Apache-2.0 | https://github.com/open-mmlab/mmpose |
| FFmpeg(LGPL ビルド) | 動画の読み込み | LGPL-3.0 以降 | https://ffmpeg.org/ |
| pywebview | アプリのウィンドウ | BSD-3-Clause | https://github.com/r0x0r/pywebview |
| pythonnet / clr_loader | pywebview から .NET を呼ぶ | MIT | https://github.com/pythonnet/pythonnet |
| Microsoft Edge WebView2(Microsoft.Web.WebView2.*.dll) | 画面の表示 | Microsoft の WebView2 SDK のライセンス | https://www.nuget.org/packages/Microsoft.Web.WebView2 |
| DirectML(onnxruntime の DirectML.dll) | GPU での骨格推定 | Microsoft の DirectML のライセンス | https://www.nuget.org/packages/Microsoft.AI.DirectML |
| OpenCV に入っている FFmpeg(opencv_videoio_ffmpeg*.dll) | OpenCV の動画の読み込み | LGPL-2.1 以降 | https://github.com/opencv/opencv-python |
| Roboto Condensed(app/fonts/RobotoCondensed.ttf) | 画面の文字 | SIL Open Font License 1.1 | https://github.com/googlefonts/RobotoCondensed |
| Fira Mono(app/fonts/FiraMono-*.ttf) | 画面の数字 | SIL Open Font License 1.1 | https://github.com/mozilla/Fira |
| Noto Sans JP(app/fonts/NotoSansJP-VF.ttf) | 画面の日本語 | SIL Open Font License 1.1 | https://github.com/notofonts/noto-cjk |
| bottle | pywebview の部品 | MIT | https://github.com/bottlepy/bottle |
| proxy_tools | pywebview の部品 | MIT | https://pypi.org/project/proxy_tools/ |
| cffi / pycparser | clr_loader の部品 | MIT-0 / BSD-3-Clause | https://github.com/python-cffi/cffi |
| typing_extensions | pywebview の部品 | PSF-2.0 | https://github.com/python/typing_extensions |
| tqdm | rtmlib の部品 | MPL-2.0 と MIT | https://github.com/tqdm/tqdm |
| setuptools / packaging | Python のパッケージの部品 | MIT / Apache-2.0 か BSD-2-Clause | https://github.com/pypa/setuptools |
| PyInstaller の起動部分 | exe の起動 | GPL-2.0 以降(作った exe への例外付き) | https://pyinstaller.org/ |
| OpenBLAS(NumPy と SciPy の DLL) | 数値計算 | BSD-3-Clause | https://github.com/OpenMathLib/OpenBLAS |
| Tcl/Tk | フォルダの選択(ブラウザで開いたとき) | Tcl/Tk License | https://www.tcl-lang.org/ |
| libffi | Python の部品 | MIT | https://github.com/libffi/libffi |
| OpenSSL(libcrypto / libssl) | Python の通信 | Apache-2.0 | https://www.openssl.org/ |
| Microsoft Visual C++ ランタイム(msvcp140.dll など) | 実行環境 | Microsoft のソフトウェア ライセンス(再頒布可能ファイル) | https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist |

## FFmpeg について

exe 版の `ffmpeg\` フォルダにある FFmpeg は、[BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds) の LGPL 版(shared)を、変更せずにそのまま同梱したものです。

- ソースコードは https://ffmpeg.org/download.html と https://github.com/BtbN/FFmpeg-Builds から入手できます。
- pitchcut は FFmpeg を別のプログラムとして呼び出しているだけで、組み込んではいません。`ffmpeg\` フォルダの中身を、自分で用意した FFmpeg に差し替えて使うこともできます。
- 同梱した版と入手元は `ffmpeg\SOURCE.txt` にあります。
- ライセンス本文は `ffmpeg\LICENSE.txt`(LGPL v3)と `ffmpeg\GPL-3.0.txt` にあります。

## モデルについて

ボールを見つけるモデル(`assets/ball.onnx` と `assets/ball2.onnx`)は、pitchcut の作者が自分で撮った試合の動画から一から学習したもので、本体と同じ MIT License です。動画に写っている投手の許可を得て公開しています。モデルには数値の重みだけが入っており、学習に使った動画は含まれていません。ほかのモデルの重みは使っていません。`ball2.onnx` のネットワークの構造は [WASB](https://github.com/nttcom/WASB-SBDT)(MIT License, Copyright (c) 2023 NTT Communications Corporation)に含まれる HRNet(MIT License, Copyright (c) Microsoft)を小さくしたものです。

RTMPose と YOLOX のモデルは、OpenMMLab が [rtmlib](https://github.com/Tau-J/rtmlib) 向けに配布している ONNX 版を、変更せずにそのまま同梱しています。
