# voicevox_core_cpp

[VOICEVOX](https://github.com/VOICEVOX/voicevox_core) の音声合成を **C++ だけで**、
**ONNX Runtime を使わずに**動かす実装です。ONNX ファイルの読み込みから推論まで
全部この中に入っています。外部ライブラリはゼロ（protobuf も zlib も JSON ライブラリも使いません）。

作りは [yolov11_cpp](https://github.com/yomei-o/yolov11_cpp) の `pure/onnx.hpp` +
`pure/onnx_run.hpp`（自前 protobuf デコーダ + グラフインタプリタ）と同じ方針で、
VOICEVOX のモデルが必要とする演算子まで広げたものです。

## 何ができるか

AquesTalk風記法 → 音長・音高の推論 → 波形生成 → WAV。voicevox_core と同じ 3 モデルを使います。

| モデル | 入力 | 出力 |
| --- | --- | --- |
| `predict_duration` | 音素列 | 各音素の長さ（秒） |
| `predict_intonation` | モーラ + アクセント | 各モーラの音高（log F0） |
| `decode` | f0 + 音素 one-hot | 波形（24kHz モノラル） |

**ONNX Runtime との一致**: 同じモデル・同じ入力で、

- `predict_duration` / `predict_intonation` / `decode` の出力が最大誤差 3.3e-6（float32 の丸め相当）
- 合成した WAV はサンプル数まで一致、波形の SNR 66.8 dB（差の rms 0.7 LSB）

## ビルド

Windows / Visual Studio 2022:

```powershell
.\build.ps1
```

CMake が通れば他のプラットフォームでも動きます（依存は標準ライブラリと `std::thread` のみ）。

## 使い方

```powershell
# 引数: [AquesTalk風記法] [スタイルID] [出力WAV] [モデル (ディレクトリ or .vvm)]
.\build\Release\voicevox.exe "ズンダモ'ンナノダ" 3 out.wav .\model

# ONNX の中身を見る
.\build\Release\onnx_info.exe .\model\d.onnx

# ONNX 3 つを 1 つの .vvm (zip) に固める
.\build\Release\pack_vvm.exe .\model zundamon.vvm
.\build\Release\voicevox.exe "コンニチワ'" 3 out.wav zundamon.vvm

# ONNX Runtime と数値を突き合わせるための固定入力実行
.\build\Release\engine_check.exe .\model .\out
```

`VV_ONNX_TRACE=1` を立てると、ノードごとの出力（形・合計・先頭の値）が標準エラーに出ます。
ONNX Runtime の結果と 1 行ずつ突き合わせるとき用です。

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
src/onnx/         ONNX エンジン本体
  pb.h            protobuf のワイヤ形式デコーダ
  model.h/.cpp    onnx.proto の構造体 + パーサ（サブグラフも読む）
  tensor.h        テンソルとシーケンス値
  ops.h/.cpp      演算子カーネル
  runtime.h/.cpp  グラフインタプリタ（Loop のスコープ、不要になった中間値の解放）
src/util/         zip（deflate 展開込み）と JSON。どちらも自前
src/kana.*        AquesTalk風記法のパーサ
src/synthesizer.* 音長・音高・波形のパイプライン
src/vvm.*         VVM (zip) の読み込み
tools/            onnx_info / pack_vvm / engine_check
```

### 実装した演算子

VOICEVOX の 3 モデルに出てくるものを実装しています（37 種）。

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

MIT。voicevox_core 由来のパイプライン仕様に合わせてありますが、コードは新規実装です。
モデルデータは含みません。
