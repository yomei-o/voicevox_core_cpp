// VVM (VOICEVOX の音声モデルファイル) を読む。実体は manifest.json 入りの zip。
//
// 配布されている VVM の中身は `vv_bin` (暗号化 ONNX) で、復号できるのは
// voicevox_onnxruntime だけ。このライブラリが読めるのは type が "onnx" の
// 平文モデルだけで、自分で固めた VVM を想定している。
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vvm {

// manifest.json の "id" (UUID) を 16 バイトにしたもの。
using ModelId = std::array<uint8_t, 16>;

// "xxxxxxxx-xxxx-..." を 16 バイトにする。書式が違えば false。
bool ParseUuid(const std::string& text, ModelId* out);
// 16 バイトを UUID の文字列にする。
std::string FormatUuid(const ModelId& id);

class Package {
 public:
  explicit Package(const std::string& utf8_path);

  const std::string& metas_json() const { return metas_json_; }
  // manifest に id があったか。無ければ中身から作った値が id() に入る。
  bool has_id() const { return has_id_; }
  const ModelId& id() const { return id_; }
  const std::map<int, int64_t>& style_to_inner_voice_id() const { return style_to_inner_; }

  const std::vector<uint8_t>& predict_duration() const { return predict_duration_; }
  const std::vector<uint8_t>& predict_intonation() const { return predict_intonation_; }
  const std::vector<uint8_t>& decode() const { return decode_; }

 private:
  ModelId id_{};
  bool has_id_ = false;
  std::string metas_json_;
  std::map<int, int64_t> style_to_inner_;
  std::vector<uint8_t> predict_duration_;
  std::vector<uint8_t> predict_intonation_;
  std::vector<uint8_t> decode_;
};

}  // namespace vvm
