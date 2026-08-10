// OpenJTalk による日本語テキスト解析。
//
// AquesTalk風記法なら読みもアクセントも決まっているので要らないが、
// 生の日本語テキスト (漢字かな交じり) からアクセント句を作るにはこれが要る。
// voicevox_core と同じく、フルコンテキストラベルを経由してアクセント句に変換する。
//
// VV_WITH_OPEN_JTALK を付けずにビルドすると、コンストラクタが例外を投げる
// だけのスタブになる (API は変わらない)。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "query.h"

namespace vv {

class OpenJtalk {
 public:
  // open_jtalk_dic_utf_8-1.11 を展開したディレクトリを渡す。
  explicit OpenJtalk(const std::string& dic_dir);
  ~OpenJtalk();
  OpenJtalk(const OpenJtalk&) = delete;
  OpenJtalk& operator=(const OpenJtalk&) = delete;

  // OpenJTalk 付きでビルドされているか。
  static bool available();

  // 日本語テキスト -> アクセント句 (音長と音高は 0 のまま)。
  std::vector<AccentPhrase> CreateAccentPhrases(const std::string& text);
  // フルコンテキストラベルをそのまま返す (デバッグ用)。
  std::vector<std::string> ExtractFullContext(const std::string& text);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// フルコンテキストラベル列 -> アクセント句。
// voicevox_core の full_context_label.rs と同じ規則で切る。
std::vector<AccentPhrase> AccentPhrasesFromLabels(const std::vector<std::string>& labels);

}  // namespace vv
