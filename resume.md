# resume.md — 現状と残り

最終更新: 2026-08-10

## これは何

VOICEVOX の音声合成を C++ だけで、ONNX Runtime を使わずに動かす実装。
ONNX のパース（自前 protobuf デコーダ）から推論（自前グラフインタプリタ）まで
全部リポジトリの中にある。voicevox_core と C API 互換。

<https://github.com/yomei-o/voicevox_core_cpp>

## 動いていること（検証済み）

| 項目 | 検証方法 | 結果 |
| --- | --- | --- |
| 3 モデルの推論 | `engine_check` の固定入力を ONNX Runtime と比較 | 最大誤差 3.3e-6 |
| 合成（カナ入力） | ORT 版が作った WAV と比較 | 長さ一致・SNR 66.8 dB |
| OpenJTalk 解析 | 同じ C プログラムを本家 `voicevox_core.dll` と自前 DLL にリンクして比較 | 4 文で**完全一致** |
| TTS（テキスト入力） | 同上、`voicevox_synthesizer_tts` の WAV を比較 | 長さ一致・SNR 65.0 dB |
| 自前 `.vvm` | 本家 `voicevox_core.dll` に読ませる | 読める（manifest に `id` (UUID) が要る） |
| ネイティブ速度 | 音声 4.75 秒 | 9.2 秒（実時間比 1.94x、4 スレッド） |

数値が完全一致しないのは畳み込みの足し算の順序が ORT と違うため。可聴域では区別できない。

## 残り

### WASM のテストはまだ

- **node ではビルドも合成も通っている**（出力はネイティブ版と最大 15 LSB 差）。
  `-fexceptions` が無いと例外で abort する、`-msimd128` で 2.25 倍速くなる、
  `-sNODERAWFS=1` だと `getcwd` が失敗する、までは分かっている。
- **未確認なのはここから先**:
  - ブラウザ実機（Chrome / Safari）で動かしていない。`-sNODERAWFS=1` は
    ブラウザでは使えないので、モデルの読ませ方（MEMFS / fetch / IndexedDB）を決める必要がある。
  - JS から呼ぶ入口（Embind か `EXPORTED_FUNCTIONS` で C API を出す）を作っていない。
    今あるのは CLI の実行ファイルだけ。
  - 55MB の decode モデルをどう配るか（分割・圧縮・キャッシュ）を決めていない。
  - `-pthread`（SharedArrayBuffer）版を試していない。今は 1 スレッド。
  - OpenJTalk 込みの WASM はビルドと node 実行までは確認済みだが、
    辞書 100MB をブラウザでどう配るかは未検討。

### 速度

- 音声 1 秒あたり約 2 秒（この機械は ARM64 上の x64 エミュレーションなので、
  実機の x86-64 ならもっと速いはず）。内訳は Conv 64% → タイル化と
  要素演算の並列化で 13.4 秒 → 9.2 秒まで来た。
- まだ手はある: Conv を im2col + GEMM にする、kernel=1 の畳み込みを行列積に落とす、
  AVX2 の明示的な使用（このマシンでは逆に遅くなったが実機では効くはず）。

### C API の未対応

呼ぶとエラーコードが返り、標準エラーに理由が出る。

- 歌唱合成（`*_sing_*` / `frame_synthesis`）— モデルもロジックも未実装
- ユーザー辞書（`voicevox_user_dict_*`）
- GPU モード
- `outputSamplingRate` が 24000 以外（リサンプリング未実装）

## 落とし穴（次にやるとき用）

- `emsdk_env.bat` は対話シェルを開いてしまい、`cmd /c` から呼ぶと固まる。
  `build_wasm.ps1` はツールチェインファイルを直接指定して回避している。
- 本家の `voicevox_core.h` は Windows で無条件に `__declspec(dllimport)` を張るので、
  C API を使うサンプルは静的ライブラリではなく DLL にリンクする必要がある。
- open_jtalk の `mecab.h` は C++ のテンプレートを含むので `extern "C"` で包めない。
  `njd.h` → `mecab2njd.h` の順序依存もある。
- モデルデータは再配布不可。`model/` は `.gitignore` に入れてある。
