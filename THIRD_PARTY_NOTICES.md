# 使っているソフトウェアとモデル

pitchcut 本体は MIT License です。exe 版には、次のソフトウェアとモデルが同梱されています。

| 名前 | 用途 | ライセンス | 入手元 |
|---|---|---|---|
| Python | 実行環境 | PSF License | https://www.python.org/ |
| NumPy | 数値計算 | BSD-3-Clause ほか | https://numpy.org/ |
| SciPy | 捕球音の検出 | BSD-3-Clause | https://scipy.org/ |
| OpenCV (opencv-python-headless) | 画像処理 | Apache-2.0 | https://github.com/opencv/opencv-python |
| ONNX Runtime (onnxruntime-directml) | 骨格推定の実行 | MIT | https://github.com/microsoft/onnxruntime |
| rtmlib | 骨格推定の前後処理 | Apache-2.0 | https://github.com/Tau-J/rtmlib |
| RTMPose-s (body7) | 骨格推定モデル | Apache-2.0 | https://github.com/open-mmlab/mmpose |
| YOLOX-tiny (HumanArt) | 人物検出モデル | Apache-2.0 | https://github.com/open-mmlab/mmpose |
| FFmpeg(LGPL ビルド) | 動画の読み込み | LGPL-2.1 以降 | https://ffmpeg.org/ |

## FFmpeg について

exe 版の `ffmpeg\` フォルダにある FFmpeg は、[BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds) の LGPL 版(shared)を、変更せずにそのまま同梱したものです。

- ソースコードは https://ffmpeg.org/download.html と https://github.com/BtbN/FFmpeg-Builds から入手できます。
- pitchcut は FFmpeg を別のプログラムとして呼び出しているだけで、組み込んではいません。`ffmpeg\` フォルダの中身を、自分で用意した FFmpeg に差し替えて使うこともできます。
- ライセンス本文は `ffmpeg\LICENSE.txt` にあります。

## モデルについて

RTMPose と YOLOX のモデルは、OpenMMLab が [rtmlib](https://github.com/Tau-J/rtmlib) 向けに配布している ONNX 版を、変更せずにそのまま同梱しています。
