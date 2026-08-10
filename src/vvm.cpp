#include "vvm.h"

#include <stdexcept>

#include "json.h"
#include "zip.h"

namespace vvm {
namespace {

std::string ToString(const std::vector<uint8_t>& bytes) {
  return std::string(bytes.begin(), bytes.end());
}

int HexValue(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

}  // namespace

bool ParseUuid(const std::string& text, ModelId* out) {
  std::string hex;
  for (const char c : text) {
    if (c == '-') continue;
    if (HexValue(c) < 0) return false;
    hex.push_back(c);
  }
  if (hex.size() != 32) return false;
  for (size_t k = 0; k < 16; ++k) {
    (*out)[k] = static_cast<uint8_t>(HexValue(hex[2 * k]) * 16 + HexValue(hex[2 * k + 1]));
  }
  return true;
}

std::string FormatUuid(const ModelId& id) {
  static const char* kHex = "0123456789abcdef";
  std::string out;
  for (size_t k = 0; k < id.size(); ++k) {
    if (k == 4 || k == 6 || k == 8 || k == 10) out.push_back('-');
    out.push_back(kHex[id[k] >> 4]);
    out.push_back(kHex[id[k] & 0x0f]);
  }
  return out;
}

Package::Package(const std::string& utf8_path) {
  const zip::Archive archive(utf8_path);
  const json::Value manifest = json::Parse(ToString(archive.Read("manifest.json")));

  if (const json::Value* version = manifest.Get("vvm_format_version")) {
    if (version->AsInt() != 1) {
      throw std::runtime_error("VVM: 対応しているのは vvm_format_version 1 だけです (この VVM は " +
                               std::to_string(version->AsInt()) + ")");
    }
  }

  // 本家の VVM は manifest に UUID を持つ。無い場合は VoiceModel 側で
  // 中身のハッシュから作るので、ここでは有無だけ覚えておく。
  if (const json::Value* id = manifest.Get("id")) {
    if (!ParseUuid(id->AsString(), &id_)) {
      throw std::runtime_error("VVM: manifest の id が UUID ではありません: " + id->AsString());
    }
    has_id_ = true;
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
