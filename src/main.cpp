// voicevox_core_cpp のサンプル。
//
//   ONNX 3 つ (pd/pi/d) か VVM を読む -> AquesTalk風記法をパース
//   -> 音長・音高を推論 -> 波形を生成 -> WAV 保存 & 再生
//
// ONNX Runtime には依存していない。推論は src/onnx/ の自前エンジンが行う。

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>

#include <mmsystem.h>
#endif

#include "ops.h"
#include "open_jtalk.h"
#include "synthesizer.h"

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
// Windows の argv は UTF-8 ではなく ANSI (日本語環境なら CP932) で渡ってくる。
// 読みをコマンドラインで渡せるように、ワイド文字版から UTF-8 に変換し直す。
std::vector<std::string> Utf8Args() {
  int argc = 0;
  LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
  if (!wargv) return {};

  std::vector<std::string> args;
  for (int i = 0; i < argc; ++i) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? static_cast<size_t>(n - 1) : 0, '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
    args.push_back(std::move(s));
  }
  LocalFree(wargv);
  return args;
}
#endif

// モデルディレクトリの中からファイルを 1 つ選ぶ。
// VVM 内の名前 (pd/pi/d) と、フルネーム (predict_duration など) の両方を見る。
fs::path FindModel(const fs::path& dir, std::initializer_list<const char*> names) {
  for (const char* name : names) {
    const fs::path path = dir / (std::string(name) + ".onnx");
    if (fs::is_regular_file(path)) return path;
  }
  std::string tried;
  for (const char* name : names) tried += std::string(tried.empty() ? "" : " / ") + name + ".onnx";
  throw std::runtime_error(dir.u8string() + " に " + tried + " がありません");
}

// Emscripten の NODERAWFS では getcwd が失敗することがあるので、
// 絶対パスにできなければ渡された文字列をそのまま返す。
std::string Displayable(const fs::path& path) {
  std::error_code ec;
  const fs::path absolute = fs::absolute(path, ec);
  return (ec ? path : absolute).u8string();
}

double SecondsSince(std::chrono::steady_clock::time_point start) {
  const auto now = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(now - start).count();
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  const std::vector<std::string> args = Utf8Args();
#else
  const std::vector<std::string> args(argv, argv + argc);
#endif
  (void)argc;
  (void)argv;

  // 引数: [読み] [話者ID] [出力WAVパス] [モデル (ディレクトリ or .vvm)]
  // 読みは AquesTalk風記法か、日本語テキスト (OpenJTalk 付きでビルドしたとき)。
  const std::string text =
      (args.size() > 1) ? args[1]
                        : u8"ズンダモ'ンナノダ、シイプラスプラス'ノ/オエ'ヌエヌエックスエンジンカラ/"
                          u8"シャベッテ'ルノダ";
  const int style_id = (args.size() > 2) ? std::atoi(args[2].c_str()) : 3;
  const fs::path wav_path = fs::u8path(args.size() > 3 ? args[3] : std::string("out.wav"));
  const fs::path model_path =
      fs::u8path(args.size() > 4 ? args[4] : std::string(VV_MODEL_DIR));

  try {
    const auto load_start = std::chrono::steady_clock::now();
    std::unique_ptr<vv::Synthesizer> synthesizer;

    if (fs::is_directory(model_path)) {
      const fs::path pd = FindModel(model_path, {"pd", "predict_duration"});
      const fs::path pi = FindModel(model_path, {"pi", "predict_intonation"});
      const fs::path d = FindModel(model_path, {"d", "decode"});
      std::printf("モデル: %s\n", Displayable(model_path).c_str());
      for (const fs::path& p : {pd, pi, d}) {
        std::printf("  %-24s %6.1f MB\n", p.filename().u8string().c_str(),
                    static_cast<double>(fs::file_size(p)) / (1024.0 * 1024.0));
      }
      synthesizer =
          vv::Synthesizer::FromOnnxFiles(pd.u8string(), pi.u8string(), d.u8string());
    } else {
      std::printf("モデル: %s (VVM)\n", Displayable(model_path).c_str());
      synthesizer = vv::Synthesizer::FromVvm(model_path.u8string());
    }

    // AquesTalk風記法かどうかは、アクセント記号があるかで見分ける。
    // 日本語テキストのときだけ OpenJTalk の辞書を読む。
    const bool is_kana = text.find('\'') != std::string::npos;
    if (!is_kana && vv::OpenJtalk::available()) {
      try {
        synthesizer->set_open_jtalk(std::make_shared<vv::OpenJtalk>(VV_OPEN_JTALK_DIC_DIR));
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[警告] OpenJTalk の辞書を読めません: %s\n", e.what());
      }
    }
    std::printf("読み込み %.2f 秒 / スレッド %d\n\n", SecondsSince(load_start),
                onnx::ops::ThreadCount());

    std::printf("読み (%s): %s\n", is_kana ? u8"AquesTalk風記法" : u8"日本語テキスト", text.c_str());
    const auto query_start = std::chrono::steady_clock::now();
    vv::AudioQuery query = is_kana ? synthesizer->CreateAudioQueryFromKana(text, style_id)
                                   : synthesizer->CreateAudioQuery(text, style_id);
    std::printf("音長・音高の推論 %.2f 秒\n", SecondsSince(query_start));

    // 好みで調整できる。speed_scale を上げると早口になる。
    query.speed_scale = 1.0f;
    query.pitch_scale = 0.0f;
    query.intonation_scale = 1.0f;
    query.volume_scale = 1.0f;

    std::printf("合成中 (style_id=%d)...\n", style_id);
    const auto synthesis_start = std::chrono::steady_clock::now();
    const std::vector<float> wave = synthesizer->Synthesis(query, style_id, true);
    const double synthesis_seconds = SecondsSince(synthesis_start);
    const double audio_seconds = static_cast<double>(wave.size()) / vv::kSamplingRate;
    std::printf("波形の生成 %.2f 秒 (音声 %.2f 秒 / 実時間比 %.2fx)\n", synthesis_seconds,
                audio_seconds, synthesis_seconds / (audio_seconds > 0 ? audio_seconds : 1));

    const std::vector<uint8_t> wav = vv::WavFromWave(wave, query.volume_scale);
    std::ofstream out(wav_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(wav.data()), static_cast<std::streamsize>(wav.size()));
    if (!out) {
      std::fprintf(stderr, "[エラー] %s に書き込めません\n", wav_path.u8string().c_str());
      return 1;
    }
    out.close();
    std::printf("保存しました: %s\n", Displayable(wav_path).c_str());

#ifdef _WIN32
    std::printf("再生中...\n");
    if (!PlaySoundA(reinterpret_cast<LPCSTR>(wav.data()), nullptr, SND_MEMORY | SND_SYNC)) {
      std::fprintf(stderr, "[警告] 再生に失敗しました。WAV ファイルは保存済みです。\n");
    }
#endif
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[エラー] %s\n", e.what());
    return 1;
  }
  return 0;
}
