// AudioQuery / AccentPhrase / Mora と JSON の相互変換。
// フィールド名は voicevox_core 0.16 に合わせてある
// (accent_phrases の中は snake_case、AudioQuery の設定値だけ camelCase)。
#pragma once

#include <string>
#include <vector>

#include "query.h"

namespace vv {

std::string ToJson(const Mora& mora);
std::string ToJson(const AccentPhrase& accent_phrase);
std::string ToJson(const AudioQuery& query);
std::string ToJson(const std::vector<AccentPhrase>& accent_phrases);

// 失敗したら std::runtime_error。
Mora MoraFromJson(const std::string& text);
AccentPhrase AccentPhraseFromJson(const std::string& text);
AudioQuery AudioQueryFromJson(const std::string& text);
std::vector<AccentPhrase> AccentPhrasesFromJson(const std::string& text);

// 音素名 <-> 音素 ID。未知の名前は例外。
const char* PhonemeName(int id);

}  // namespace vv
