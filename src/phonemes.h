// 音素 ID の定義。
// 並びは voicevox_core の `PhonemeCode` と同じで、decode モデルの one-hot 次元 (45) に対応する。
#pragma once

#include <cstddef>
#include <string>

namespace vv {

inline constexpr const char* kPhonemes[] = {
    "pau", "A",  "E",  "I",  "N",  "O",  "U",  "a",  "b",  "by", "ch", "cl",
    "d",   "dy", "e",  "f",  "g",  "gw", "gy", "h",  "hy", "i",  "j",  "k",
    "kw",  "ky", "m",  "my", "n",  "ny", "o",  "p",  "py", "r",  "ry", "s",
    "sh",  "t",  "ts", "ty", "u",  "v",  "w",  "y",  "z",
};
inline constexpr int kNumPhonemes = static_cast<int>(std::size(kPhonemes));
static_assert(kNumPhonemes == 45, "decode モデルの phoneme 次元と一致すること");

// 子音なしを表す値。predict_intonation の consonant_phoneme_list で使う。
inline constexpr int kNoConsonant = -1;

// 音素名から ID を引く。見つからなければ -1。
inline int PhonemeId(const std::string& name) {
  for (int i = 0; i < kNumPhonemes; ++i) {
    if (name == kPhonemes[i]) return i;
  }
  return -1;
}

// モーラの末尾になりうる音素か (母音・撥音・促音・無音)。
// voicevox_core の `MoraTail` に相当し、モーラ境界の判定に使う。
inline bool IsMoraTail(int id) {
  switch (id) {
    case 0:   // pau
    case 1:   // A
    case 2:   // E
    case 3:   // I
    case 4:   // N
    case 5:   // O
    case 6:   // U
    case 7:   // a
    case 11:  // cl
    case 14:  // e
    case 21:  // i
    case 30:  // o
    case 40:  // u
      return true;
    default:
      return false;
  }
}

// 無声 (f0 を 0 にする) 音素か。voicevox_core の `MoraTail::is_unvoiced`。
inline bool IsUnvoiced(int id) {
  switch (id) {
    case 0:   // pau
    case 1:   // A
    case 2:   // E
    case 3:   // I
    case 5:   // O
    case 6:   // U
    case 11:  // cl
      return true;
    default:
      return false;
  }
}

}  // namespace vv
