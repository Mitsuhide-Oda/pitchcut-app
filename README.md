# pitchcut

野球の試合動画(1イニング分)から、投手が投げた瞬間を自動で見つけるツールです。見つけた球ごとに動画を頭出しして、球種・コース・打者の左右を入れ、CSV に書き出せます。

- 投手の「足を上げて踏み出す」動きを骨格推定で見つけて1球と数えます。誰が投げているかは見ないので、どの投手の動画にも使えます。
- 記録上の球数を入れておくと、検出数と比べて一致・不一致を出します。
- すべて手元の PC で動きます。動画をどこかに送ることはありません。

動作環境は Windows 10 / 11 です。画面の表示には Windows 標準の WebView2(Microsoft Edge と同じ仕組み)を使います。GPU(DirectX 12 対応なら AMD・NVIDIA・Intel のどれでも)があれば GPU で、なければ CPU で動きます。

## 使い方(exe 版)

1. [Releases](../../releases) から `pitchcut-windows.zip` をダウンロードして展開します。
2. `pitchcut.exe` をダブルクリックします。PITCHCUT のウィンドウが開きます。
   - 初回は Windows SmartScreen の警告が出ることがあります。「詳細情報 → 実行」で起動できます。
3. 「フォルダを選ぶ」で動画フォルダを選びます。
4. 試合とイニングを選んで「解析する」を押します。5分の動画で、GPU なら約2分、CPU なら約4分かかります。
5. 確認画面で検出した球を見直し、球種・コースを入れて「CSV 書き出し」を押します。

ウィンドウを閉じると終了します。解析結果は `%LOCALAPPDATA%\pitchcut\runs` に保存されます。

## 動画の置き方

```
動画フォルダ/
  2026_03_06_相手校/
    2026_03_06_相手校_1回.mov
    2026_03_06_相手校_2回_1.mov   ← 1イニングが複数ファイルなら _1, _2 …
    2026_03_06_相手校_2回_2.mov
```

- フォルダ名の先頭が `2026_03_06` の形なら、日付として読みます。
- ファイル名に `_1回` があれば、イニングとして読みます。同じイニングの複数ファイルは1つにまとめます。
- 名前がこの形でなくても使えます。日付とイニングは画面で入れてください。

解析のときに、確認画面で再生するための軽い動画(H.264)を一緒に作ります。iPhone の動画(HEVC)でも、HEVC ビデオ拡張機能なしで再生できます。この動画は1イニングあたり 100〜300MB ほどの容量を使うので、要らなくなった結果は結果一覧の「削除」で消してください(元の動画は消えません)。

撮り方の目安は次のとおりです。

- バックネット裏や一塁側・三塁側から、投手の全身が映るように撮ります。
- 打者だけにズームした動画では数えられません。
- 録画を始める前に投げた球は数えられません。1球目の前から撮ってください。

## 確認画面の操作

右下の「?」にキー操作の一覧があります。主なものは次のとおりです。

| 操作 | キー |
|---|---|
| 前後の球 | Alt+← → / PageUp PageDown |
| 球種(一球毎の表示) | 矢印キー(同時押しで斜め)、1〜9 |
| 再生 / 停止 | Space、動画をクリック |
| コマ送り / コマ戻し | `.` / `,` |
| 再生速度 | `<` / `>` |
| 動画の拡大 | マウスホイール、`0` で元に戻す |
| 全画面 | F(Esc で戻る) |
| 誤検出として外す | Delete |
| 今の位置に投球を追加 | A |
| 打者の左右 | B |

## ソースから動かす

Python 3.11 以上と [ffmpeg](https://ffmpeg.org/) が必要です(ffmpeg は PATH に通しておきます)。

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install --no-deps rtmlib==0.0.16
.venv\Scripts\python pitchcut_app.py
```

いつものブラウザで開きたいときは `--browser` を付けます。

rtmlib を依存なしで入れるのは、rtmlib が CPU 版の onnxruntime を一緒に入れてしまい、GPU 版(onnxruntime-directml)と競合するためです。

コマンドラインだけで解析することもできます。

```powershell
.venv\Scripts\python pitchcut.py 動画.mov --date 2026/03/06 --inning 1回裏 --expected 18 --out 結果フォルダ
```

骨格推定のモデルは、初回の解析時に OpenMMLab の配布元から自動でダウンロードされます。

## exe を作る

```powershell
.venv\Scripts\pip install pyinstaller
.venv\Scripts\python build.py
```

`dist\pitchcut\` に exe 版ができます。`build.py` は、モデルと ffmpeg を手元にそろえてから PyInstaller を呼びます。

## ライセンス

MIT License です。詳しくは [LICENSE](LICENSE) を見てください。

使っている主なソフトウェアとモデルのライセンスは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) にまとめています。
