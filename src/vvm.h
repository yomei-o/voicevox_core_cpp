// VVM (VOICEVOX の音声モデルファイル) を読む。実体は manifest.json 入りの zip。
//
// 配布されている VVM の中身は `vv_bin` (暗号化 ONNX) で、復号できるのは
// voicevox_onnxruntime だけ。このライブラリが読めるのは type が "onnx" の
// 平文モデルだけで、自分で固めた VVM を想定している。
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vvm {

class Package {
 public:
  explicit Package(const std::string& utf8_path);

  const std::string& metas_json() const { return metas_json_; }
  const std::map<int, int64_t>& style_to_inner_voice_id() const { return style_to_inner_; }

  const std::vector<uint8_t>& predict_duration() const { return predict_duration_; }
  const std::vector<uint8_t>& predict_intonation() const { return predict_intonation_; }
  const std::vector<uint8_t>& decode() const { return decode_; }

 private:
  std::string metas_json_;
  std::map<int, int64_t> style_to_inner_;
  std::vector<uint8_t> predict_duration_;
  std::vector<uint8_t> predict_intonation_;
  std::vector<uint8_t> decode_;
};

}  // namespace vvm
