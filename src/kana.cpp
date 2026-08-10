#include "kana.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_map>

#include "mora_table.h"
#include "phonemes.h"

namespace vv {
namespace {

constexpr const char* kUnvoiceSymbol = "_";
constexpr const char* kAccentSymbol = "'";
constexpr const char* kNoPauseDelimiter = "/";
constexpr const char* kPauseDelimiter = u8"、";
constexpr const char* kInterrogationMark = u8"？";

// カタカナ表記 (先頭に "_" が付くこともある) からモーラを引く表。
struct MoraSpec {
  std::string text;  // "_" を除いたカタカナ
  int consonant;
  int vowel;
};

const std::unordered_map<std::string, MoraSpec>& Text2Mora() {
  static const std::unordered_map<std::string, MoraSpec> table = [] {
    std::unordered_map<std::string, MoraSpec> map;
    for (const MoraEntry& e : kMoraTable) {
      const int consonant = (e.consonant[0] == '\0') ? kNoConsonant : PhonemeId(e.consonant);
      const int vowel = PhonemeId(e.vowel);
      map.emplace(e.kana, MoraSpec{e.kana, consonant, vowel});

      // 有声母音 a/i/u/e/o には無声版 A/I/U/E/O がある。
      const std::string unvoiced_name(1, static_cast<char>(std::toupper(e.vowel[0])));
      const int unvoiced = (e.vowel[1] == '\0') ? PhonemeId(unvoiced_name) : -1;
      if (unvoiced >= 0 && unvoiced != vowel) {
        map.emplace(kUnvoiceSymbol + std::string(e.kana), MoraSpec{e.kana, consonant, unvoiced});
      }
    }
    return map;
  }();
  return table;
}

// UTF-8 文字列を 1 コードポイントずつに分割する。
std::vector<std::string> SplitCodePoints(const std::string& s) {
  std::vector<std::string> out;
  for (size_t i = 0; i < s.size();) {
    const auto c = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    if ((c & 0xF8) == 0xF0) {
      len = 4;
    } else if ((c & 0xF0) == 0xE0) {
      len = 3;
    } else if ((c & 0xE0) == 0xC0) {
      len = 2;
    }
    len = std::min(len, s.size() - i);
    out.push_back(s.substr(i, len));
    i += len;
  }
  return out;
}

// モーラ表のキーの最大長 (コードポイント数)。"_リョ" のような 3 文字が最長。
constexpr size_t kMaxMoraLen = 3;

AccentPhrase TextToAccentPhrase(const std::string& phrase) {
  const std::vector<std::string> cps = SplitCodePoints(phrase);
  const auto& text2mora = Text2Mora();

  AccentPhrase result;
  bool accent_found = false;

  for (size_t i = 0; i < cps.size();) {
    if (cps[i] == kAccentSymbol) {
      if (i == 0) throw std::runtime_error("アクセント核が句の先頭にあります: " + phrase);
      if (accent_found) throw std::runtime_error("アクセント核が 2 つあります: " + phrase);
      result.accent = result.moras.size();  // ここまでに読んだモーラ数 = 1 始まりの位置
      accent_found = true;
      ++i;
      continue;
    }

    // 最長一致でモーラを切り出す。アクセント記号はまたがない。
    size_t matched = 0;
    const auto* spec = static_cast<const MoraSpec*>(nullptr);
    std::string candidate;
    for (size_t len = 1; len <= kMaxMoraLen && i + len <= cps.size(); ++len) {
      if (cps[i + len - 1] == kAccentSymbol) break;
      candidate += cps[i + len - 1];
      const auto it = text2mora.find(candidate);
      if (it != text2mora.end()) {
        matched = len;
        spec = &it->second;
      }
    }
    if (matched == 0) {
      throw std::runtime_error("読めない文字があります: " + phrase + " (" + cps[i] + " 付近)");
    }

    Mora mora;
    mora.text = spec->text;
    mora.consonant = spec->consonant;
    mora.vowel = spec->vowel;
    result.moras.push_back(std::move(mora));
    i += matched;
  }

  if (!accent_found) {
    throw std::runtime_error("アクセント核 (') がありません: " + phrase);
  }
  return result;
}

}  // namespace

std::vector<AccentPhrase> ParseKana(const std::string& kana) {
  std::vector<AccentPhrase> result;
  if (kana.empty()) return result;

  const std::vector<std::string> cps = SplitCodePoints(kana);
  std::string phrase;

  for (size_t i = 0; i <= cps.size(); ++i) {
    const bool at_end = (i == cps.size());
    const bool pause = !at_end && cps[i] == kPauseDelimiter;
    const bool no_pause = !at_end && cps[i] == kNoPauseDelimiter;
    if (!at_end && !pause && !no_pause) {
      phrase += cps[i];
      continue;
    }

    if (phrase.empty()) {
      throw std::runtime_error("空のアクセント句があります (" + std::to_string(result.size()) +
                               " 番目)");
    }

    // 句末の "？" は疑問形のフラグ。
    const std::string mark = kInterrogationMark;
    bool interrogative = false;
    if (phrase.size() >= mark.size() && phrase.compare(phrase.size() - mark.size(), mark.size(),
                                                       mark) == 0) {
      interrogative = true;
      phrase.resize(phrase.size() - mark.size());
    }
    if (phrase.find(mark) != std::string::npos) {
      throw std::runtime_error("？ は句末にしか置けません: " + phrase);
    }

    AccentPhrase accent_phrase = TextToAccentPhrase(phrase);
    accent_phrase.is_interrogative = interrogative;
    if (pause) {
      Mora pause_mora;
      pause_mora.text = kPauseDelimiter;
      pause_mora.consonant = kNoConsonant;
      pause_mora.vowel = PhonemeId("pau");
      accent_phrase.pause_mora = pause_mora;
    }
    result.push_back(std::move(accent_phrase));
    phrase.clear();
  }
  return result;
}

}  // namespace vv
