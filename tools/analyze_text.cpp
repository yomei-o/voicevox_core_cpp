// OpenJTalk の解析結果だけを見る道具。モデルは要らない。
//
//   analyze_text "こんにちは、ずんだもんなのだ" [辞書ディレクトリ]
//   analyze_text --labels "..."     フルコンテキストラベルをそのまま出す
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#include "audio_query.h"
#include "open_jtalk.h"

namespace {

#ifdef _WIN32
std::vector<std::string> Utf8Args() {
  int argc = 0;
  LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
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

  size_t next = 1;
  bool show_labels = false;
  if (next < args.size() && args[next] == "--labels") {
    show_labels = true;
    ++next;
  }
  const std::string text = next < args.size() ? args[next++] : u8"こんにちは、ずんだもんなのだ";
  const std::string dic_dir = next < args.size() ? args[next++] : VV_OPEN_JTALK_DIC_DIR;

  try {
    vv::OpenJtalk open_jtalk(dic_dir);
    if (show_labels) {
      for (const std::string& label : open_jtalk.ExtractFullContext(text)) {
        std::printf("%s\n", label.c_str());
      }
      return 0;
    }

    const std::vector<vv::AccentPhrase> accent_phrases = open_jtalk.CreateAccentPhrases(text);
    std::printf("テキスト: %s\n", text.c_str());
    std::printf("アクセント句 %zu 個\n", accent_phrases.size());
    for (const vv::AccentPhrase& ap : accent_phrases) {
      std::string reading;
      for (const vv::Mora& mora : ap.moras) reading += mora.text;
      std::printf("  %-24s アクセント %zu%s%s\n", reading.c_str(), ap.accent,
                  ap.pause_mora ? u8" + ポーズ" : "",
                  ap.is_interrogative ? u8" (疑問形)" : "");
    }
    std::printf("\n%s\n", vv::ToJson(accent_phrases).c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[エラー] %s\n", e.what());
    return 1;
  }
  return 0;
}
