# voicevox_core_cpp

[VOICEVOX](https://github.com/VOICEVOX/voicevox_core) の音声合成を **C++ だけで**、
**ONNX Runtime を使わずに**動かす実装です。ONNX ファイルの読み込みから推論まで
全部この中に入っています。**voicevox_core と C API 互換**なので、`voicevox_core.dll`
を差し替えるだけで既存のコードから使えます。

推論エンジンの作りは [yolov11_cpp](https://github.com/yomei-o/yolov11_cpp) の
`pure/onnx.hpp` + `pure/onnx_run.hpp`（自前 protobuf デコーダ + グラフインタプリタ）と
同じ方針で、VOICEVOX のモデルが必要とする演算子まで広げたものです。

## 本家との一致

同じ C プログラムを本家の `voicevox_core.dll` と自前の `voicevox_core.dll` に
それぞれリンクし、同じ VVM・同じ辞書・同じ文で比べた結果:

| 比べたもの | 結果 |
| --- | --- |
| `voicevox_open_jtalk_rc_analyze` (アクセント句) | **完全一致** (4 文で検証) |
| `voicevox_synthesizer_tts` (WAV) | サンプル数・フォーマット一致、**SNR 65 dB** (差の rms 0.8 LSB) |
| 3 モデル単体の出力 | 最大誤差 3.3e-6 (float32 の丸め相当) |

波形が完全一致しないのは、畳み込みの足し算の順序が ONNX Runtime と違うためです。
可聴域では区別できません。

## できること

| | AquesTalk風記法 | 日本語テキスト |
| --- | --- | --- |
| `VV_WITH_OPEN_JTALK=ON` (既定) | ○ | ○ |
| `VV_WITH_OPEN_JTALK=OFF` | ○ | × |

OpenJTalk が要るのは「漢字かな交じり文 → 読み + アクセント」の変換だけです。
AquesTalk風記法は読みもアクセントも決まっているので、OFF でも喋れます。

使うモデルは voicevox_core と同じ 3 つです。

| モデル | 入力 | 出力 |
| --- | --- | --- |
現状と残りは [resume.md](resume.md) にまとめてあります。
（**WASM はブラウザでのテストがまだです。** node では動いています。）

| `predict_duration` | 音素列 | 各音素の長さ（秒） |
| `predict_intonation` | モーラ + アクセント | 各モーラの音高（log F0） |
| `decode` | f0 + 音素 one-hot | 波形（24kHz モノラル） |

## ビルド

Windows / Visual Studio 2022:

```powershell
.\build.ps1
```

CMake が通れば他のプラットフォームでも動きます。オプション:

```
-DVV_WITH_OPEN_JTALK=OFF   日本語テキスト解析を外す (依存が標準ライブラリだけになる)
-DVV_NO_THREADS=ON         std::thread を使わない (WASM 用。Emscripten では既定で ON)
-DVV_MODEL_DIR=<path>      モデルの既定の置き場
```

OpenJTalk の辞書 (`third_party/open_jtalk_dic_utf_8-1.11.tar.gz`) は
初回の CMake 実行時に `build/` へ展開されます。

### WASM (Emscripten)

```powershell
.\build_wasm.ps1 -Emsdk C:\path\to\emsdk       # OpenJTalk 無し
.\build_wasm.ps1 -Emsdk C:\path\to\emsdk -OpenJtalk
```

`emsdk_env.bat` は対話シェルを開いてしまうことがあるので、スクリプトは呼ばずに
ツールチェインファイルを直接指定しています。付けているリンクオプション:

- `-fexceptions` … Emscripten は既定で例外を投げると abort するため必須
- `-msimd128` … WebAssembly SIMD。**これだけで 2.25 倍速くなる**（`-DVV_WASM_SIMD=OFF` で外せる）
- `-sALLOW_MEMORY_GROWTH=1` … decode だけで 55MB あるため
- `-sNODERAWFS=1` … node からそのままファイルを読むため（ブラウザ向けには外す）

スレッドは既定で使いません（`-pthread` を付けたときだけ有効）。
node での実測（1 スレッド、この機械は ARM64 上の x64 エミュレーション）:

| | 音声 1.06 秒の生成 |
| --- | --- |
| WASM (SIMD 無し) | 35.6 秒 |
| WASM (SIMD 有り) | 15.8 秒 |
| ネイティブ (4 スレッド) | 6.0 秒 |

出力はネイティブ版と同じ長さ・最大 15 LSB 差（float32 の丸め相当）です。

## 使い方

```powershell
# 引数: [読み] [スタイルID] [出力WAV] [モデル (ディレクトリ or .vvm)]
.\build\Release\voicevox.exe "ズンダモ'ンナノダ" 3 out.wav .\model
.\build\Release\voicevox.exe "こんにちは、ずんだもんなのだ" 3 out.wav .\zundamon.vvm

# ONNX 3 つを 1 つの .vvm (zip) に固める。本家の voicevox_core でも読める形式。
.\build\Release\pack_vvm.exe .\model zundamon.vvm

# OpenJTalk の解析結果だけを見る (モデル不要)
.\build\Release\analyze_text.exe "本日は晴天なり"

# ONNX の中身を見る
.\build\Release\onnx_info.exe .\model\d.onnx

# C API だけを使うサンプル (voicevox_core.dll にリンクしている)
.\build\Release\c_api_sample.exe .\zundamon.vvm 3 out.wav "コンニチワ'"

# ONNX Runtime と数値を突き合わせるための固定入力実行
.\build\Release\engine_check.exe .\model .\out
```

デバッグ用の環境変数:

- `VV_ONNX_TRACE=1` … ノードごとの出力（形・合計・先頭の値）を標準エラーに出す
- `VV_ONNX_PROFILE=1` … 演算子ごとの合計時間を最後に出す

## C API

`include/voicevox_core.h` は本家 0.16.4 のヘッダそのものです。

**動くもの**: バージョン取得、ONNX Runtime ハンドル、`voicevox_voice_model_file_*`、
`voicevox_synthesizer_*`（読み込み・アンロード・metas・`create_audio_query`
（カナ / テキスト両方）・`create_accent_phrases`・`replace_*`・`synthesis`・`tts`）、
`voicevox_open_jtalk_rc_*`、`voicevox_audio_query_create_from_accent_phrases`、
検証系、`voicevox_json_free` / `voicevox_wav_free` / `voicevox_error_result_to_message`。

**未対応** (呼ぶとエラーコードが返り、標準エラーに理由が出ます):
歌唱合成 (`*_sing_*` / `frame_synthesis`)、ユーザー辞書 (`voicevox_user_dict_*`)、
GPU モード、`outputSamplingRate` が 24000 以外（リサンプリング未実装）。

`voicevox_get_version()` は `"0.16.4-cpp"` を返します。

## モデルの用意

**モデルデータはこのリポジトリに含まれていません。** VOICEVOX の音声モデルは
CORE 本体（MIT）とは別の利用規約で、再配布もリバースエンジニアリングも認められていないためです。

このリポジトリが読めるのは**平文の ONNX** だけです。配布されている `.vvm` の中身は
`vv_bin`（暗号化された ONNX）で、復号できるのは VOICEVOX が配布する
`voicevox_onnxruntime` だけなので、そのままでは読めません。

`model/` に次の 3 ファイルを置いてください（名前は `predict_duration.onnx` /
`predict_intonation.onnx` / `decode.onnx` でも可）。

```
model/pd.onnx    predict_duration
model/pi.onnx    predict_intonation
model/d.onnx     decode
```

平文 ONNX の入手先としては、voicevox_core の
[`model/sample.vvm`](https://github.com/VOICEVOX/voicevox_core/tree/0.16.4/model)
（ダミー話者のサンプルモデル。type が `onnx`）があります。

## 中身

```
include/voicevox_core.h   本家 0.16.4 の C API ヘッダ (MIT)
src/onnx/                 ONNX エンジン本体
  pb.h                    protobuf のワイヤ形式デコーダ
  model.h/.cpp            onnx.proto の構造体 + パーサ（サブグラフも読む）
  tensor.h                テンソルとシーケンス値
  ops.h/.cpp              演算子カーネル
  runtime.h/.cpp          グラフインタプリタ（Loop のスコープ、中間値の解放、計測）
src/util/                 zip (deflate 展開込み) と JSON。どちらも自前
src/kana.*                AquesTalk風記法のパーサ
src/open_jtalk.*          OpenJTalk とフルコンテキストラベルの解釈
src/audio_query.*         AudioQuery と JSON の相互変換
src/synthesizer.*         音長・音高・波形のパイプライン
src/vvm.*                 VVM (zip) の読み込み
src/c_api.cpp             voicevox_core 互換の C API
third_party/open_jtalk/   OpenJTalk (修正BSD)。辞書は tar.gz で同梱
tools/                    onnx_info / pack_vvm / analyze_text / engine_check / c_api_sample
```

### 実装した演算子

VOICEVOX の 3 モデルに出てくるものを実装しています。

```
Add Sub Mul Div Pow Sqrt Sin Cos Exp Log Neg Abs Reciprocal Floor Ceil
Equal Greater Less And Or Not Where Clip Cast Identity Constant
Sigmoid Tanh Relu LeakyRelu Softmax ReduceMean ReduceSum ReduceMax
MatMul Conv ConvTranspose GRU
Shape Reshape Transpose Unsqueeze Squeeze Expand Concat Split Slice
Gather ScatterND ConstantOfShape Range Tile
SplitToSequence ConcatFromSequence SequenceAt SequenceLength
Loop If
```

Conv / ConvTranspose は 1 次元のみです。VOICEVOX のモデル（HiFi-GAN 系）の畳み込みは
全て 1D なので、2D 以上は実装していません。

## ライセンス

本体は MIT。`third_party/open_jtalk` は修正BSD (名古屋工業大学ほか)、
`include/voicevox_core.h` は voicevox_core (MIT) 由来です。
モデルデータは含みません。
