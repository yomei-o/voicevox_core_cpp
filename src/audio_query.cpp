#include "audio_query.h"

#include <stdexcept>

#include "phonemes.h"
#include "json.h"

namespace vv {
namespace {

void WriteMora(json::Writer& w, const Mora& mora) {
  w.BeginObject();
  w.Key("text").String(mora.text);
  w.Key("consonant");
  if (mora.consonant >= 0) w.String(PhonemeName(mora.consonant));
  else w.Null();
  w.Key("consonant_length");
  if (mora.consonant >= 0) w.Float(mora.consonant_length);
  else w.Null();
  w.Key("vowel").String(PhonemeName(mora.vowel));
  w.Key("vowel_length").Float(mora.vowel_length);
  w.Key("pitch").Float(mora.pitch);
  w.EndObject();
}

void WriteAccentPhrase(json::Writer& w, const AccentPhrase& ap) {
  w.BeginObject();
  w.Key("moras").BeginArray();
  for (const Mora& mora : ap.moras) WriteMora(w, mora);
  w.EndArray();
  w.Key("accent").Int(static_cast<int64_t>(ap.accent));
  w.Key("pause_mora");
  if (ap.pause_mora) WriteMora(w, *ap.pause_mora);
  else w.Null();
  w.Key("is_interrogative").Bool(ap.is_interrogative);
  w.EndObject();
}

Mora ReadMora(const json::Value& value) {
  Mora mora;
  mora.text = value.At("text").AsString();
  if (const json::Value* consonant = value.Get("consonant"); consonant && !consonant->IsNull()) {
    mora.consonant = PhonemeId(consonant->AsString());
    if (mora.consonant < 0) throw std::runtime_error("未知の子音です: " + consonant->AsString());
    if (const json::Value* length = value.Get("consonant_length"); length && !length->IsNull()) {
      mora.consonant_length = static_cast<float>(length->AsNumber());
    }
  }
  const std::string vowel = value.At("vowel").AsString();
  mora.vowel = PhonemeId(vowel);
  if (mora.vowel < 0) throw std::runtime_error("未知の母音です: " + vowel);
  mora.vowel_length = static_cast<float>(value.At("vowel_length").AsNumber());
  mora.pitch = static_cast<float>(value.At("pitch").AsNumber());
  return mora;
}

AccentPhrase ReadAccentPhrase(const json::Value& value) {
  AccentPhrase ap;
  for (const json::Value& mora : value.At("moras").array) ap.moras.push_back(ReadMora(mora));
  ap.accent = static_cast<size_t>(value.At("accent").AsInt());
  if (const json::Value* pause = value.Get("pause_mora"); pause && !pause->IsNull()) {
    ap.pause_mora = ReadMora(*pause);
  }
  if (const json::Value* interrogative = value.Get("is_interrogative");
      interrogative && !interrogative->IsNull()) {
    ap.is_interrogative = interrogative->AsBool();
  }
  return ap;
}

float ReadFloat(const json::Value& object, const char* key, float fallback) {
  const json::Value* value = object.Get(key);
  return (value && !value->IsNull()) ? static_cast<float>(value->AsNumber()) : fallback;
}

}  // namespace

const char* PhonemeName(int id) {
  if (id < 0 || id >= kNumPhonemes) throw std::runtime_error("音素 ID が範囲外です");
  return kPhonemes[id];
}

std::string ToJson(const Mora& mora) {
  json::Writer w;
  WriteMora(w, mora);
  return w.str();
}

std::string ToJson(const AccentPhrase& accent_phrase) {
  json::Writer w;
  WriteAccentPhrase(w, accent_phrase);
  return w.str();
}

std::string ToJson(const std::vector<AccentPhrase>& accent_phrases) {
  json::Writer w;
  w.BeginArray();
  for (const AccentPhrase& ap : accent_phrases) WriteAccentPhrase(w, ap);
  w.EndArray();
  return w.str();
}

std::string ToJson(const AudioQuery& query) {
  json::Writer w;
  w.BeginObject();
  w.Key("accent_phrases").BeginArray();
  for (const AccentPhrase& ap : query.accent_phrases) WriteAccentPhrase(w, ap);
  w.EndArray();
  w.Key("speedScale").Float(query.speed_scale);
  w.Key("pitchScale").Float(query.pitch_scale);
  w.Key("intonationScale").Float(query.intonation_scale);
  w.Key("volumeScale").Float(query.volume_scale);
  w.Key("prePhonemeLength").Float(query.pre_phoneme_length);
  w.Key("postPhonemeLength").Float(query.post_phoneme_length);
  w.Key("outputSamplingRate").Int(query.output_sampling_rate);
  w.Key("outputStereo").Bool(query.output_stereo);
  w.Key("kana");
  if (query.kana) w.String(*query.kana);
  else w.Null();
  w.EndObject();
  return w.str();
}

Mora MoraFromJson(const std::string& text) { return ReadMora(json::Parse(text)); }

AccentPhrase AccentPhraseFromJson(const std::string& text) {
  return ReadAccentPhrase(json::Parse(text));
}

std::vector<AccentPhrase> AccentPhrasesFromJson(const std::string& text) {
  const json::Value value = json::Parse(text);
  if (!value.IsArray()) throw std::runtime_error("AccentPhrase の配列ではありません");
  std::vector<AccentPhrase> out;
  for (const json::Value& item : value.array) out.push_back(ReadAccentPhrase(item));
  return out;
}

AudioQuery AudioQueryFromJson(const std::string& text) {
  const json::Value value = json::Parse(text);
  AudioQuery query;
  for (const json::Value& item : value.At("accent_phrases").array) {
    query.accent_phrases.push_back(ReadAccentPhrase(item));
  }
  query.speed_scale = ReadFloat(value, "speedScale", 1.f);
  query.pitch_scale = ReadFloat(value, "pitchScale", 0.f);
  query.intonation_scale = ReadFloat(value, "intonationScale", 1.f);
  query.volume_scale = ReadFloat(value, "volumeScale", 1.f);
  query.pre_phoneme_length = ReadFloat(value, "prePhonemeLength", 0.1f);
  query.post_phoneme_length = ReadFloat(value, "postPhonemeLength", 0.1f);
  if (const json::Value* rate = value.Get("outputSamplingRate"); rate && !rate->IsNull()) {
    query.output_sampling_rate = static_cast<int>(rate->AsInt());
  }
  if (const json::Value* stereo = value.Get("outputStereo"); stereo && !stereo->IsNull()) {
    query.output_stereo = stereo->AsBool();
  }
  if (const json::Value* kana = value.Get("kana"); kana && !kana->IsNull()) {
    query.kana = kana->AsString();
  }
  return query;
}

}  // namespace vv
