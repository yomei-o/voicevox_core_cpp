// AudioQuery とその構成要素。VOICEVOX ENGINE / voicevox_core の AudioQuery と同じ構造。
#pragma once

#include <optional>
#include <string>
#include <vector>

namespace vv {

// モーラ (子音 + 母音)。長さと音高は推論で埋まる。
struct Mora {
  std::string text;                 // カタカナ表記
  int consonant = -1;               // 音素 ID。子音が無ければ -1
  float consonant_length = 0.f;     // 秒
  int vowel = 0;                    // 音素 ID
  float vowel_length = 0.f;         // 秒
  float pitch = 0.f;                // log F0
};

// アクセント句。
struct AccentPhrase {
  std::vector<Mora> moras;
  size_t accent = 1;                // アクセント核の位置 (1 始まり)
  std::optional<Mora> pause_mora;   // 句の後ろの無音
  bool is_interrogative = false;
};

struct AudioQuery {
  std::vector<AccentPhrase> accent_phrases;
  float speed_scale = 1.f;
  float pitch_scale = 0.f;
  float intonation_scale = 1.f;
  float volume_scale = 1.f;
  float pre_phoneme_length = 0.1f;
  float post_phoneme_length = 0.1f;
  int output_sampling_rate = 24000;
  bool output_stereo = false;
  std::optional<std::string> kana;  // AquesTalk風記法。無いこともある
};

}  // namespace vv
