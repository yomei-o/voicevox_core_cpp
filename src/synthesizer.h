// VOICEVOX の 3 モデルを自前の ONNX エンジンで動かす音声合成器。
//
//   predict_duration   音素列            -> 各音素の長さ
//   predict_intonation モーラ + アクセント -> 各モーラの音高 (log F0)
//   decode             f0 + 音素 one-hot  -> 波形
//
// ONNX Runtime には依存しない。src/onnx/ のインタプリタが全部やる。
// 分け方は voicevox_core に合わせてあり、C API (src/c_api.cpp) はこの上に薄く乗る。
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "query.h"

namespace vv {

// VOICEVOX のモデルが出力する波形のサンプリングレート。
inline constexpr int kSamplingRate = 24000;

// 音声モデルの識別子。voicevox_core の VoicevoxVoiceModelId と同じ 16 バイト。
using VoiceModelId = std::array<uint8_t, 16>;

class OpenJtalk;

// 音声モデル 1 つ分。VVM でも平文 ONNX 3 つでも読める。
class VoiceModel {
 public:
  // VVM (zip)。manifest.json の type は "onnx" のみ対応。
  explicit VoiceModel(const std::string& vvm_path);
  // 平文の ONNX 3 ファイル。style_id はモデル内部の話者 ID としてそのまま使う。
  VoiceModel(const std::string& predict_duration_onnx,
             const std::string& predict_intonation_onnx, const std::string& decode_onnx);
  ~VoiceModel();
  VoiceModel(const VoiceModel&) = delete;
  VoiceModel& operator=(const VoiceModel&) = delete;

  const VoiceModelId& id() const { return id_; }
  // VVM に入っていた metas.json。ONNX 直読みのときは合成したものを返す。
  const std::string& metas_json() const { return metas_json_; }

  bool HasStyle(int style_id) const;
  int64_t InnerVoiceId(int style_id) const;

  // 以下は Synthesizer から呼ぶ。
  std::vector<float> PredictDuration(const std::vector<int64_t>& phonemes, int64_t inner_id) const;
  std::vector<float> PredictIntonation(const std::vector<int64_t>& vowels,
                                       const std::vector<int64_t>& consonants,
                                       const std::vector<int64_t>& start_accent,
                                       const std::vector<int64_t>& end_accent,
                                       const std::vector<int64_t>& start_accent_phrase,
                                       const std::vector<int64_t>& end_accent_phrase,
                                       int64_t inner_id) const;
  std::vector<float> Decode(const std::vector<float>& f0, const std::vector<float>& phoneme,
                            int64_t inner_id) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  VoiceModelId id_{};
  std::string metas_json_;
  std::map<int, int64_t> style_to_inner_;
  bool style_passthrough_ = false;  // 変換表が無いので style_id をそのまま使う
};

class Synthesizer {
 public:
  Synthesizer();
  ~Synthesizer();
  Synthesizer(const Synthesizer&) = delete;
  Synthesizer& operator=(const Synthesizer&) = delete;

  // 手軽に使うための入り口。中で VoiceModel を 1 つ読み込む。
  static std::unique_ptr<Synthesizer> FromOnnxFiles(const std::string& predict_duration_onnx,
                                                    const std::string& predict_intonation_onnx,
                                                    const std::string& decode_onnx);
  static std::unique_ptr<Synthesizer> FromVvm(const std::string& vvm_path);

  void LoadVoiceModel(std::shared_ptr<VoiceModel> model);
  void UnloadVoiceModel(const VoiceModelId& id);
  bool IsLoadedVoiceModel(const VoiceModelId& id) const;
  bool IsLoadedStyle(int style_id) const;
  // 読み込み済みモデルの metas を 1 つの JSON 配列にまとめる。
  std::string CreateMetasJson() const;

  // 日本語テキストを解析するのに使う。設定しなければテキスト入力の API は使えない。
  void set_open_jtalk(std::shared_ptr<OpenJtalk> open_jtalk);
  bool has_open_jtalk() const { return open_jtalk_ != nullptr; }

  // --- AquesTalk風記法から ---
  std::vector<AccentPhrase> CreateAccentPhrasesFromKana(const std::string& kana, int style_id);
  AudioQuery CreateAudioQueryFromKana(const std::string& kana, int style_id);

  // --- 日本語テキストから (OpenJTalk が要る) ---
  std::vector<AccentPhrase> CreateAccentPhrases(const std::string& text, int style_id);
  AudioQuery CreateAudioQuery(const std::string& text, int style_id);

  // --- アクセント句の書き換え ---
  void ReplacePhonemeLength(std::vector<AccentPhrase>* accent_phrases, int style_id);
  void ReplaceMoraPitch(std::vector<AccentPhrase>* accent_phrases, int style_id);
  void ReplaceMoraData(std::vector<AccentPhrase>* accent_phrases, int style_id);

  // --- 合成 ---
  // 波形 (-1.0..1.0, 24kHz モノラル)。
  std::vector<float> Synthesis(const AudioQuery& query, int style_id,
                               bool enable_interrogative_upspeak);
  // WAV バイト列。outputStereo / outputSamplingRate を反映する。
  std::vector<uint8_t> SynthesisWav(const AudioQuery& query, int style_id,
                                    bool enable_interrogative_upspeak);
  std::vector<uint8_t> TtsFromKana(const std::string& kana, int style_id,
                                   bool enable_interrogative_upspeak);
  std::vector<uint8_t> Tts(const std::string& text, int style_id,
                           bool enable_interrogative_upspeak);

 private:
  // style_id を持つモデルを探す。無ければ例外。
  const VoiceModel& Find(int style_id, int64_t* inner_id) const;

  std::vector<std::shared_ptr<VoiceModel>> models_;
  std::shared_ptr<OpenJtalk> open_jtalk_;
};

// 24kHz モノラルの float 波形を 16bit PCM の WAV バイト列にする。
std::vector<uint8_t> WavFromWave(const std::vector<float>& wave, float volume_scale,
                                 int sampling_rate = kSamplingRate, bool stereo = false);

}  // namespace vv
