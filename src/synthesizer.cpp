#include "synthesizer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "audio_query.h"
#include "kana.h"
#include "runtime.h"
#include "open_jtalk.h"
#include "phonemes.h"
#include "json.h"
#include "vvm.h"

namespace vv {
namespace {

// 音が途切れるのを避けるため、decode の前後に足すフレーム数。
// voicevox_core と同じ値 (0.4 秒 * 24000Hz / 256 の四捨五入)。
constexpr size_t kPaddingFrameLength = 38;
// 1 フレームあたりのサンプル数。
constexpr size_t kSamplesPerFrame = 256;
// 音素長の下限 (秒)。
constexpr float kPhonemeLengthMinimal = 0.01f;

onnx::Tensor IntTensor(std::vector<int64_t> data, std::vector<int64_t> shape) {
  onnx::Tensor t;
  t.dtype = onnx::DType::kInt64;
  t.shape = std::move(shape);
  t.i = std::move(data);
  return t;
}

onnx::Tensor FloatTensor(std::vector<float> data, std::vector<int64_t> shape) {
  onnx::Tensor t;
  t.dtype = onnx::DType::kFloat;
  t.shape = std::move(shape);
  t.f = std::move(data);
  return t;
}

std::vector<float> Floats(const onnx::Tensor& t) {
  std::vector<float> out(t.size());
  for (size_t k = 0; k < out.size(); ++k) out[k] = t.AsFloat(k);
  return out;
}

// モデルの中身から 16 バイトの識別子を作る (FNV-1a を 2 本回したもの)。
// VVM に UUID が無いので、内容が同じなら同じ ID になるようにしてある。
VoiceModelId MakeId(const std::vector<const std::vector<uint8_t>*>& parts) {
  uint64_t low = 0xcbf29ce484222325ull;
  uint64_t high = 0x9e3779b97f4a7c15ull;
  for (const std::vector<uint8_t>* part : parts) {
    for (const uint8_t byte : *part) {
      low = (low ^ byte) * 0x100000001b3ull;
      high = (high ^ (byte + 0x9e)) * 0xff51afd7ed558ccdull;
    }
  }
  VoiceModelId id{};
  for (int k = 0; k < 8; ++k) {
    id[k] = static_cast<uint8_t>(low >> (8 * k));
    id[8 + k] = static_cast<uint8_t>(high >> (8 * k));
  }
  return id;
}

// VOICEVOX ENGINE と挙動を合わせるため、四捨五入ではなく偶数丸めをする。
// 既定の丸めモード (FE_TONEAREST) の nearbyint がちょうどそれ。
float RoundTiesEven(float v) { return std::nearbyint(v); }

// アクセント句を平坦なモーラ列にする (pause_mora も 1 モーラとして含む)。
std::vector<Mora*> FlattenMoras(std::vector<AccentPhrase>& accent_phrases) {
  std::vector<Mora*> flat;
  for (AccentPhrase& ap : accent_phrases) {
    for (Mora& m : ap.moras) flat.push_back(&m);
    if (ap.pause_mora) flat.push_back(&*ap.pause_mora);
  }
  return flat;
}

// 前後を無音 (pau) で挟んだ音素列。
std::vector<int> PhonemeList(const std::vector<Mora*>& flat) {
  std::vector<int> phonemes{PhonemeId("pau")};
  for (const Mora* m : flat) {
    if (m->consonant >= 0) phonemes.push_back(m->consonant);
    phonemes.push_back(m->vowel);
  }
  phonemes.push_back(PhonemeId("pau"));
  return phonemes;
}

// 音素列をモーラ単位に割る。
// vowels[k] はモーラ末尾の音素、consonants[k] はその直前の子音 (無ければ -1)、
// vowel_indexes[k] は vowels[k] の音素列中の位置。
void SplitMora(const std::vector<int>& phonemes, std::vector<int64_t>* consonants,
               std::vector<int64_t>* vowels, std::vector<int64_t>* vowel_indexes) {
  vowels->clear();
  vowel_indexes->clear();
  for (size_t i = 0; i < phonemes.size(); ++i) {
    if (IsMoraTail(phonemes[i])) {
      vowels->push_back(phonemes[i]);
      vowel_indexes->push_back(static_cast<int64_t>(i));
    }
  }
  consonants->assign(1, kNoConsonant);
  for (size_t i = 0; i + 1 < vowel_indexes->size(); ++i) {
    const int64_t prev = (*vowel_indexes)[i];
    const int64_t next = (*vowel_indexes)[i + 1];
    consonants->push_back(next - prev == 1 ? kNoConsonant : phonemes[next - 1]);
  }
}

// アクセント位置を音素単位のフラグ列に展開する。
// point はモーラのインデックス。負なら末尾からの位置。
void PushOneAccentList(std::vector<int64_t>& list, const AccentPhrase& ap, int point) {
  const int len = static_cast<int>(ap.moras.size());
  for (int i = 0; i < len; ++i) {
    const int64_t value = (i == point || (point < 0 && i == len + point)) ? 1 : 0;
    list.push_back(value);
    if (ap.moras[i].consonant >= 0) list.push_back(value);
  }
  if (ap.pause_mora) list.push_back(0);
}

// 疑問形のアクセント句の末尾に、音高を上げたモーラを 1 つ足す。
void AdjustInterrogative(std::vector<AccentPhrase>& accent_phrases) {
  constexpr float kFixVowelLength = 0.15f;
  constexpr float kAdjustPitch = 0.3f;
  constexpr float kMaxPitch = 6.5f;

  for (AccentPhrase& ap : accent_phrases) {
    if (!ap.is_interrogative || ap.moras.empty()) continue;
    const Mora& last = ap.moras.back();
    if (last.pitch == 0.f) continue;

    Mora extra;
    extra.text = last.text;
    extra.consonant = kNoConsonant;
    extra.vowel = last.vowel;
    extra.vowel_length = kFixVowelLength;
    extra.pitch = std::min(last.pitch + kAdjustPitch, kMaxPitch);
    ap.moras.push_back(extra);
  }
}

}  // namespace

// ---- VoiceModel -------------------------------------------------------------

struct VoiceModel::Impl {
  std::unique_ptr<onnx::Session> predict_duration;
  std::unique_ptr<onnx::Session> predict_intonation;
  std::unique_ptr<onnx::Session> decode;
};

VoiceModel::VoiceModel(const std::string& vvm_path) : impl_(std::make_unique<Impl>()) {
  const vvm::Package package(vvm_path);
  metas_json_ = package.metas_json();
  style_to_inner_ = package.style_to_inner_voice_id();
  // manifest に UUID があればそれを使う (本家の VoicevoxVoiceModelId と同じ値になる)。
  id_ = package.has_id()
            ? package.id()
            : MakeId({&package.predict_duration(), &package.predict_intonation(),
                      &package.decode()});

  auto open = [](const std::vector<uint8_t>& bytes) {
    return std::make_unique<onnx::Session>(onnx::Session::FromMemory(bytes.data(), bytes.size()));
  };
  impl_->predict_duration = open(package.predict_duration());
  impl_->predict_intonation = open(package.predict_intonation());
  impl_->decode = open(package.decode());
}

VoiceModel::VoiceModel(const std::string& predict_duration_onnx,
                       const std::string& predict_intonation_onnx, const std::string& decode_onnx)
    : impl_(std::make_unique<Impl>()) {
  impl_->predict_duration =
      std::make_unique<onnx::Session>(onnx::Session::FromFile(predict_duration_onnx));
  impl_->predict_intonation =
      std::make_unique<onnx::Session>(onnx::Session::FromFile(predict_intonation_onnx));
  impl_->decode = std::make_unique<onnx::Session>(onnx::Session::FromFile(decode_onnx));

  // style_id -> inner_voice_id の変換表は manifest 側にあるので、ここでは持てない。
  style_passthrough_ = true;
  metas_json_ = "[]";

  const std::vector<uint8_t> path_bytes(predict_duration_onnx.begin(), predict_duration_onnx.end());
  const std::vector<uint8_t> decode_bytes(decode_onnx.begin(), decode_onnx.end());
  id_ = MakeId({&path_bytes, &decode_bytes});
}

VoiceModel::~VoiceModel() = default;

bool VoiceModel::HasStyle(int style_id) const {
  return style_passthrough_ || style_to_inner_.count(style_id) != 0;
}

int64_t VoiceModel::InnerVoiceId(int style_id) const {
  if (style_passthrough_) return style_id;
  const auto it = style_to_inner_.find(style_id);
  if (it == style_to_inner_.end()) {
    throw std::runtime_error("スタイル ID " + std::to_string(style_id) +
                             " はこのモデルに含まれていません");
  }
  return it->second;
}

std::vector<float> VoiceModel::PredictDuration(const std::vector<int64_t>& phonemes,
                                               int64_t inner_id) const {
  const auto n = static_cast<int64_t>(phonemes.size());
  const std::vector<onnx::Tensor> outputs = impl_->predict_duration->Run({
      {"phoneme_list", IntTensor(phonemes, {n})},
      {"speaker_id", IntTensor({inner_id}, {1})},
  });

  std::vector<float> lengths = Floats(outputs.at(0));
  for (float& v : lengths) v = std::max(v, kPhonemeLengthMinimal);
  return lengths;
}

std::vector<float> VoiceModel::PredictIntonation(
    const std::vector<int64_t>& vowels, const std::vector<int64_t>& consonants,
    const std::vector<int64_t>& start_accent, const std::vector<int64_t>& end_accent,
    const std::vector<int64_t>& start_accent_phrase,
    const std::vector<int64_t>& end_accent_phrase, int64_t inner_id) const {
  const auto n = static_cast<int64_t>(vowels.size());
  const std::vector<onnx::Tensor> outputs = impl_->predict_intonation->Run({
      {"length", IntTensor({n}, {})},  // スカラー
      {"vowel_phoneme_list", IntTensor(vowels, {n})},
      {"consonant_phoneme_list", IntTensor(consonants, {n})},
      {"start_accent_list", IntTensor(start_accent, {n})},
      {"end_accent_list", IntTensor(end_accent, {n})},
      {"start_accent_phrase_list", IntTensor(start_accent_phrase, {n})},
      {"end_accent_phrase_list", IntTensor(end_accent_phrase, {n})},
      {"speaker_id", IntTensor({inner_id}, {1})},
  });
  return Floats(outputs.at(0));
}

std::vector<float> VoiceModel::Decode(const std::vector<float>& f0,
                                      const std::vector<float>& phoneme, int64_t inner_id) const {
  // 前後にパディングを足す。f0 は 0、音素は pau (index 0) の one-hot。
  const size_t length = f0.size() + 2 * kPaddingFrameLength;

  std::vector<float> padded_f0(length, 0.f);
  std::copy(f0.begin(), f0.end(), padded_f0.begin() + kPaddingFrameLength);

  std::vector<float> padded_phoneme(length * kNumPhonemes, 0.f);
  for (size_t i = 0; i < kPaddingFrameLength; ++i) {
    padded_phoneme[i * kNumPhonemes] = 1.f;
    padded_phoneme[(length - 1 - i) * kNumPhonemes] = 1.f;
  }
  std::copy(phoneme.begin(), phoneme.end(),
            padded_phoneme.begin() + kPaddingFrameLength * kNumPhonemes);

  const auto len = static_cast<int64_t>(length);
  const std::vector<onnx::Tensor> outputs = impl_->decode->Run({
      {"f0", FloatTensor(std::move(padded_f0), {len, 1})},
      {"phoneme", FloatTensor(std::move(padded_phoneme), {len, kNumPhonemes})},
      {"speaker_id", IntTensor({inner_id}, {1})},
  });

  const std::vector<float> wave = Floats(outputs.at(0));

  // パディング分を波形から取り除く。
  const size_t margin = kPaddingFrameLength * kSamplesPerFrame;
  if (wave.size() < 2 * margin) throw std::runtime_error("decode の出力が短すぎます");
  return std::vector<float>(wave.begin() + margin, wave.end() - margin);
}

// ---- Synthesizer ------------------------------------------------------------

Synthesizer::Synthesizer() = default;
Synthesizer::~Synthesizer() = default;

std::unique_ptr<Synthesizer> Synthesizer::FromOnnxFiles(const std::string& predict_duration_onnx,
                                                        const std::string& predict_intonation_onnx,
                                                        const std::string& decode_onnx) {
  auto synthesizer = std::make_unique<Synthesizer>();
  synthesizer->LoadVoiceModel(std::make_shared<VoiceModel>(
      predict_duration_onnx, predict_intonation_onnx, decode_onnx));
  return synthesizer;
}

std::unique_ptr<Synthesizer> Synthesizer::FromVvm(const std::string& vvm_path) {
  auto synthesizer = std::make_unique<Synthesizer>();
  synthesizer->LoadVoiceModel(std::make_shared<VoiceModel>(vvm_path));
  return synthesizer;
}

void Synthesizer::LoadVoiceModel(std::shared_ptr<VoiceModel> model) {
  if (!model) throw std::runtime_error("音声モデルが空です");
  if (IsLoadedVoiceModel(model->id())) {
    throw std::runtime_error("この音声モデルは既に読み込まれています");
  }
  models_.push_back(std::move(model));
}

void Synthesizer::UnloadVoiceModel(const VoiceModelId& id) {
  const auto it = std::find_if(models_.begin(), models_.end(),
                               [&id](const auto& model) { return model->id() == id; });
  if (it == models_.end()) throw std::runtime_error("その音声モデルは読み込まれていません");
  models_.erase(it);
}

bool Synthesizer::IsLoadedVoiceModel(const VoiceModelId& id) const {
  return std::any_of(models_.begin(), models_.end(),
                     [&id](const auto& model) { return model->id() == id; });
}

bool Synthesizer::IsLoadedStyle(int style_id) const {
  return std::any_of(models_.begin(), models_.end(),
                     [style_id](const auto& model) { return model->HasStyle(style_id); });
}

std::string Synthesizer::CreateMetasJson() const {
  // 各モデルの metas.json (配列) を 1 つの配列に繋ぐ。
  std::string out = "[";
  bool first = true;
  for (const auto& model : models_) {
    const std::string& metas = model->metas_json();
    if (metas.empty()) continue;
    const json::Value value = json::Parse(metas);
    if (!value.IsArray()) continue;
    for (const json::Value& item : value.array) {
      if (!first) out += ",";
      out += json::Dump(item);
      first = false;
    }
  }
  return out + "]";
}

void Synthesizer::set_open_jtalk(std::shared_ptr<OpenJtalk> open_jtalk) {
  open_jtalk_ = std::move(open_jtalk);
}

const VoiceModel& Synthesizer::Find(int style_id, int64_t* inner_id) const {
  for (const auto& model : models_) {
    if (!model->HasStyle(style_id)) continue;
    if (inner_id) *inner_id = model->InnerVoiceId(style_id);
    return *model;
  }
  throw std::runtime_error("スタイル ID " + std::to_string(style_id) +
                           " のモデルが読み込まれていません");
}

std::vector<AccentPhrase> Synthesizer::CreateAccentPhrasesFromKana(const std::string& kana,
                                                                   int style_id) {
  std::vector<AccentPhrase> accent_phrases = ParseKana(kana);
  ReplaceMoraData(&accent_phrases, style_id);
  return accent_phrases;
}

std::vector<AccentPhrase> Synthesizer::CreateAccentPhrases(const std::string& text, int style_id) {
  if (!open_jtalk_) {
    throw std::runtime_error(
        "日本語テキストの解析には OpenJTalk が要ります。先に辞書を読み込んでください");
  }
  std::vector<AccentPhrase> accent_phrases = open_jtalk_->CreateAccentPhrases(text);
  ReplaceMoraData(&accent_phrases, style_id);
  return accent_phrases;
}

AudioQuery Synthesizer::CreateAudioQueryFromKana(const std::string& kana, int style_id) {
  AudioQuery query;
  query.accent_phrases = CreateAccentPhrasesFromKana(kana, style_id);
  query.kana = kana;
  return query;
}

AudioQuery Synthesizer::CreateAudioQuery(const std::string& text, int style_id) {
  AudioQuery query;
  query.accent_phrases = CreateAccentPhrases(text, style_id);
  return query;
}

void Synthesizer::ReplaceMoraData(std::vector<AccentPhrase>* accent_phrases, int style_id) {
  ReplacePhonemeLength(accent_phrases, style_id);
  ReplaceMoraPitch(accent_phrases, style_id);
}

void Synthesizer::ReplacePhonemeLength(std::vector<AccentPhrase>* accent_phrases, int style_id) {
  if (accent_phrases->empty()) return;
  int64_t inner_id = 0;
  const VoiceModel& model = Find(style_id, &inner_id);

  std::vector<Mora*> flat = FlattenMoras(*accent_phrases);
  const std::vector<int> phonemes = PhonemeList(flat);

  std::vector<int64_t> consonants, vowels, vowel_indexes;
  SplitMora(phonemes, &consonants, &vowels, &vowel_indexes);

  const std::vector<float> lengths =
      model.PredictDuration(std::vector<int64_t>(phonemes.begin(), phonemes.end()), inner_id);
  for (size_t k = 0; k < flat.size(); ++k) {
    const size_t vowel_index = static_cast<size_t>(vowel_indexes[k + 1]);
    if (flat[k]->consonant >= 0) flat[k]->consonant_length = lengths[vowel_index - 1];
    flat[k]->vowel_length = lengths[vowel_index];
  }
}

void Synthesizer::ReplaceMoraPitch(std::vector<AccentPhrase>* accent_phrases, int style_id) {
  if (accent_phrases->empty()) return;
  int64_t inner_id = 0;
  const VoiceModel& model = Find(style_id, &inner_id);

  std::vector<Mora*> flat = FlattenMoras(*accent_phrases);
  const std::vector<int> phonemes = PhonemeList(flat);

  std::vector<int64_t> consonants, vowels, vowel_indexes;
  SplitMora(phonemes, &consonants, &vowels, &vowel_indexes);

  // アクセント情報を音素単位のフラグ列にしてから、母音の位置だけ抜き出す。
  std::vector<int64_t> base_start_accent{0}, base_end_accent{0};
  std::vector<int64_t> base_start_phrase{0}, base_end_phrase{0};
  for (const AccentPhrase& ap : *accent_phrases) {
    PushOneAccentList(base_start_accent, ap, ap.accent != 1 ? 1 : 0);
    PushOneAccentList(base_end_accent, ap, static_cast<int>(ap.accent) - 1);
    PushOneAccentList(base_start_phrase, ap, 0);
    PushOneAccentList(base_end_phrase, ap, -1);
  }
  base_start_accent.push_back(0);
  base_end_accent.push_back(0);
  base_start_phrase.push_back(0);
  base_end_phrase.push_back(0);

  std::vector<int64_t> start_accent, end_accent, start_phrase, end_phrase;
  for (const int64_t i : vowel_indexes) {
    start_accent.push_back(base_start_accent[i]);
    end_accent.push_back(base_end_accent[i]);
    start_phrase.push_back(base_start_phrase[i]);
    end_phrase.push_back(base_end_phrase[i]);
  }

  std::vector<float> f0 = model.PredictIntonation(vowels, consonants, start_accent, end_accent,
                                                  start_phrase, end_phrase, inner_id);
  for (size_t i = 0; i < vowels.size(); ++i) {
    if (IsUnvoiced(static_cast<int>(vowels[i]))) f0[i] = 0.f;
  }
  for (size_t k = 0; k < flat.size(); ++k) flat[k]->pitch = f0[k + 1];
}

std::vector<float> Synthesizer::Synthesis(const AudioQuery& query, int style_id,
                                          bool enable_interrogative_upspeak) {
  int64_t inner_id = 0;
  const VoiceModel& model = Find(style_id, &inner_id);

  std::vector<AccentPhrase> accent_phrases = query.accent_phrases;
  if (enable_interrogative_upspeak) AdjustInterrogative(accent_phrases);

  std::vector<Mora*> flat = FlattenMoras(accent_phrases);
  const std::vector<int> phonemes = PhonemeList(flat);

  // 音素ごとの長さと、モーラごとの f0 を並べる。前後に無音区間を足す。
  std::vector<float> phoneme_lengths{query.pre_phoneme_length};
  std::vector<float> mora_f0{0.f};
  std::vector<bool> voiced{false};
  float f0_sum = 0.f;
  int f0_count = 0;
  for (const Mora* m : flat) {
    if (m->consonant >= 0) phoneme_lengths.push_back(m->consonant_length);
    phoneme_lengths.push_back(m->vowel_length);

    const float f0 = m->pitch * std::pow(2.f, query.pitch_scale);
    mora_f0.push_back(f0);
    voiced.push_back(f0 > 0.f);
    if (f0 > 0.f) {
      f0_sum += f0;
      ++f0_count;
    }
  }
  phoneme_lengths.push_back(query.post_phoneme_length);
  mora_f0.push_back(0.f);
  voiced.push_back(false);

  // 抑揚は「有声モーラの f0 の平均からの差」を伸縮させる。
  if (f0_count > 0) {
    const float mean = f0_sum / static_cast<float>(f0_count);
    for (size_t i = 0; i < mora_f0.size(); ++i) {
      if (voiced[i]) mora_f0[i] = (mora_f0[i] - mean) * query.intonation_scale + mean;
    }
  }

  std::vector<int64_t> consonants, vowels, vowel_indexes;
  SplitMora(phonemes, &consonants, &vowels, &vowel_indexes);

  // 音素長 (秒) をフレーム数に直し、フレーム単位の one-hot と f0 に展開する。
  constexpr float kRate = static_cast<float>(kSamplingRate) / kSamplesPerFrame;
  std::vector<float> frame_phoneme;
  std::vector<float> frame_f0;
  size_t frames_in_mora = 0;
  size_t f0_index = 0;
  size_t vowel_cursor = 0;
  for (size_t i = 0; i < phoneme_lengths.size(); ++i) {
    const auto frames = static_cast<size_t>(
        RoundTiesEven(RoundTiesEven(phoneme_lengths[i] * kRate) / query.speed_scale));
    for (size_t f = 0; f < frames; ++f) {
      frame_phoneme.resize(frame_phoneme.size() + kNumPhonemes, 0.f);
      frame_phoneme[frame_phoneme.size() - kNumPhonemes + phonemes[i]] = 1.f;
    }
    frames_in_mora += frames;

    // モーラの末尾まで来たら、そのモーラ全体に同じ f0 を敷く。
    if (vowel_cursor < vowel_indexes.size() &&
        static_cast<int64_t>(i) == vowel_indexes[vowel_cursor]) {
      frame_f0.insert(frame_f0.end(), frames_in_mora, mora_f0[f0_index]);
      ++f0_index;
      frames_in_mora = 0;
      ++vowel_cursor;
    }
  }

  return model.Decode(frame_f0, frame_phoneme, inner_id);
}

std::vector<uint8_t> Synthesizer::SynthesisWav(const AudioQuery& query, int style_id,
                                               bool enable_interrogative_upspeak) {
  if (query.output_sampling_rate != kSamplingRate) {
    throw std::runtime_error("outputSamplingRate は " + std::to_string(kSamplingRate) +
                             " にしてください (リサンプリングは未実装)");
  }
  const std::vector<float> wave = Synthesis(query, style_id, enable_interrogative_upspeak);
  return WavFromWave(wave, query.volume_scale, query.output_sampling_rate, query.output_stereo);
}

std::vector<uint8_t> Synthesizer::TtsFromKana(const std::string& kana, int style_id,
                                              bool enable_interrogative_upspeak) {
  const AudioQuery query = CreateAudioQueryFromKana(kana, style_id);
  return SynthesisWav(query, style_id, enable_interrogative_upspeak);
}

std::vector<uint8_t> Synthesizer::Tts(const std::string& text, int style_id,
                                      bool enable_interrogative_upspeak) {
  const AudioQuery query = CreateAudioQuery(text, style_id);
  return SynthesisWav(query, style_id, enable_interrogative_upspeak);
}

std::vector<uint8_t> WavFromWave(const std::vector<float>& wave, float volume_scale,
                                 int sampling_rate, bool stereo) {
  const uint16_t channels = stereo ? 2 : 1;
  const uint32_t data_size = static_cast<uint32_t>(wave.size() * 2 * channels);
  std::vector<uint8_t> wav;
  wav.reserve(44 + data_size);

  auto put = [&wav](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    wav.insert(wav.end(), b, b + n);
  };
  auto put_u32 = [&put](uint32_t v) { put(&v, 4); };
  auto put_u16 = [&put](uint16_t v) { put(&v, 2); };

  const auto rate = static_cast<uint32_t>(sampling_rate);
  put("RIFF", 4);
  put_u32(36 + data_size);
  put("WAVEfmt ", 8);
  put_u32(16);                         // fmt チャンクのサイズ
  put_u16(1);                          // PCM
  put_u16(channels);
  put_u32(rate);
  put_u32(rate * 2 * channels);        // バイト/秒
  put_u16(static_cast<uint16_t>(2 * channels));  // ブロックサイズ
  put_u16(16);                         // ビット深度
  put("data", 4);
  put_u32(data_size);

  for (const float sample : wave) {
    const float v = std::clamp(sample * volume_scale, -1.f, 1.f);
    const auto pcm = static_cast<int16_t>(v * 32767.f);
    for (uint16_t c = 0; c < channels; ++c) put_u16(static_cast<uint16_t>(pcm));
  }
  return wav;
}

}  // namespace vv
