// VOICEVOX の 3 モデルを自前の ONNX エンジンで動かす音声合成器。
//
//   predict_duration   音素列            -> 各音素の長さ
//   predict_intonation モーラ + アクセント -> 各モーラの音高 (log F0)
//   decode             f0 + 音素 one-hot  -> 波形
//
// ONNX Runtime には依存しない。src/onnx/ のインタプリタが全部やる。
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "query.h"

namespace vv {

// VOICEVOX のモデルが出力する波形のサンプリングレート。
inline constexpr int kSamplingRate = 24000;

class Synthesizer {
 public:
  // 平文の ONNX 3 ファイルから読む。
  Synthesizer(const std::string& predict_duration_onnx,
              const std::string& predict_intonation_onnx, const std::string& decode_onnx);
  // VVM (zip) から読む。manifest.json の type は "onnx" のみ対応。
  explicit Synthesizer(const std::string& vvm_path);

  ~Synthesizer();
  Synthesizer(const Synthesizer&) = delete;
  Synthesizer& operator=(const Synthesizer&) = delete;

  // VVM に入っていた metas.json。ONNX 直読みのときは空。
  const std::string& metas_json() const { return metas_json_; }

  bool HasStyle(int style_id) const {
    return style_passthrough_ || style_to_inner_.count(style_id) != 0;
  }

  // AquesTalk風記法 -> AudioQuery。音長と音高が推論で埋まった状態で返る。
  AudioQuery CreateAudioQueryFromKana(const std::string& kana, int style_id);

  // AudioQuery -> 波形 (-1.0..1.0, 24kHz モノラル)。
  std::vector<float> Synthesis(const AudioQuery& query, int style_id,
                               bool enable_interrogative_upspeak);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  std::string metas_json_;
  std::map<int, int64_t> style_to_inner_;  // style_id -> モデル内部の話者 ID
  bool style_passthrough_ = false;

  int64_t InnerVoiceId(int style_id) const;
  std::vector<float> PredictDuration(const std::vector<int64_t>& phonemes, int64_t inner_id);
  std::vector<float> PredictIntonation(const std::vector<int64_t>& vowels,
                                       const std::vector<int64_t>& consonants,
                                       const std::vector<int64_t>& start_accent,
                                       const std::vector<int64_t>& end_accent,
                                       const std::vector<int64_t>& start_accent_phrase,
                                       const std::vector<int64_t>& end_accent_phrase,
                                       int64_t inner_id);
  std::vector<float> Decode(const std::vector<float>& f0, const std::vector<float>& phoneme,
                            int64_t inner_id);
};

// 24kHz モノラルの float 波形を 16bit PCM の WAV バイト列にする。
std::vector<uint8_t> WavFromWave(const std::vector<float>& wave, float volume_scale);

}  // namespace vv
