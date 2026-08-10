#include "vvm.h"

#include <stdexcept>

#include "util/json.h"
#include "util/zip.h"

namespace vvm {
namespace {

std::string ToString(const std::vector<uint8_t>& bytes) {
  return std::string(bytes.begin(), bytes.end());
}

}  // namespace

Package::Package(const std::string& utf8_path) {
  const zip::Archive archive(utf8_path);
  const json::Value manifest = json::Parse(ToString(archive.Read("manifest.json")));

  if (const json::Value* version = manifest.Get("vvm_format_version")) {
    if (version->AsInt() != 1) {
      throw std::runtime_error("VVM: 対応しているのは vvm_format_version 1 だけです (この VVM は " +
                               std::to_string(version->AsInt()) + ")");
    }
  }

  const std::string metas_filename =
      manifest.Has("metas_filename") ? manifest.At("metas_filename").AsString() : "metas.json";
  if (archive.Has(metas_filename)) metas_json_ = ToString(archive.Read(metas_filename));

  const json::Value& talk = manifest.At("talk");
  if (const json::Value* table = talk.Get("style_id_to_inner_voice_id")) {
    for (const auto& [style, inner] : table->object) {
      style_to_inner_[std::stoi(style)] = inner.AsInt();
    }
  }

  // manifest の "type" は vv_bin (暗号化) と onnx (平文) がある。読めるのは後者だけ。
  auto load = [&](const char* key) {
    const json::Value& entry = talk.At(key);
    const std::string type = entry.At("type").AsString();
    if (type == "vv_bin") {
      throw std::runtime_error(
          "VVM: " + std::string(key) +
          " が vv_bin (暗号化 ONNX) です。復号できるのは voicevox_onnxruntime だけなので、"
          "この実装では読めません");
    }
    if (type != "onnx") throw std::runtime_error("VVM: 未知のモデル形式です: " + type);
    return archive.Read(entry.At("filename").AsString());
  };
  predict_duration_ = load("predict_duration");
  predict_intonation_ = load("predict_intonation");
  decode_ = load("decode");
}

}  // namespace vvm
