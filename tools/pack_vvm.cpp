// ONNX 3 つを 1 つの .vvm (zip) に固める。
//
//   pack_vvm <ONNX のディレクトリ> <出力.vvm> [--styles 1,3,5,7]
//
// 出来上がる VVM は voicevox_core の VVM と同じ構成 (manifest.json / metas.json /
// 各 ONNX)。ただし type は "onnx"、つまり平文。配布されている VVM は "vv_bin"
// (暗号化) なので、そちらとは中身の形式だけが違う。
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "vvm.h"
#include "json.h"
#include "zip.h"

namespace fs = std::filesystem;

namespace {

std::vector<uint8_t> ReadFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("開けません: " + path.u8string());
  in.seekg(0, std::ios::end);
  std::vector<uint8_t> bytes(static_cast<size_t>(in.tellg()));
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  return bytes;
}

fs::path FindModel(const fs::path& dir, std::initializer_list<const char*> names) {
  for (const char* name : names) {
    const fs::path path = dir / (std::string(name) + ".onnx");
    if (fs::is_regular_file(path)) return path;
  }
  throw std::runtime_error(dir.u8string() + " にモデルが足りません");
}

// 話者埋め込みの重み [話者数, 次元] から、モデルが持つ内部話者 ID の数を読む。
int64_t SpeakerCount(const std::vector<uint8_t>& model_bytes) {
  const onnx::Model model = onnx::ParseModel(model_bytes.data(), model_bytes.size());
  for (const onnx::Tensor& t : model.graph.initializers) {
    if (t.name.find("speaker_embedder.weight") != std::string::npos && t.rank() == 2) {
      return t.shape[0];
    }
  }
  return 0;
}

std::vector<int> ParseStyles(const std::string& text) {
  std::vector<int> ids;
  size_t start = 0;
  while (start <= text.size()) {
    const size_t comma = text.find(',', start);
    const std::string piece = text.substr(start, comma - start);
    if (!piece.empty()) ids.push_back(std::atoi(piece.c_str()));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return ids;
}

std::vector<uint8_t> ToBytes(const std::string& text) {
  return std::vector<uint8_t>(text.begin(), text.end());
}

// 中身から UUID を作る。同じモデルなら毎回同じ値になる。
// voicevox_core は manifest の "id" を VoicevoxVoiceModelId として使うので、
// ここを埋めておかないと本家のライブラリでは読めない。
std::string MakeUuid(const std::vector<const std::vector<uint8_t>*>& parts) {
  uint64_t low = 0xcbf29ce484222325ull;
  uint64_t high = 0x9e3779b97f4a7c15ull;
  for (const std::vector<uint8_t>* part : parts) {
    for (const uint8_t byte : *part) {
      low = (low ^ byte) * 0x100000001b3ull;
      high = (high ^ (byte + 0x9e)) * 0xff51afd7ed558ccdull;
    }
  }
  vvm::ModelId id{};
  for (int k = 0; k < 8; ++k) {
    id[k] = static_cast<uint8_t>(low >> (8 * k));
    id[8 + k] = static_cast<uint8_t>(high >> (8 * k));
  }
  // UUID v4 の体裁に整える。
  id[6] = static_cast<uint8_t>((id[6] & 0x0f) | 0x40);
  id[8] = static_cast<uint8_t>((id[8] & 0x3f) | 0x80);
  return vvm::FormatUuid(id);
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  std::system("chcp 65001 > nul");
#endif
  if (argc < 3) {
    std::fprintf(stderr,
                 "使い方: pack_vvm <ONNX のディレクトリ> <出力.vvm> [--styles 1,3,5,7]\n");
    return 1;
  }

  try {
    const fs::path dir = fs::u8path(argv[1]);
    const fs::path out = fs::u8path(argv[2]);

    std::vector<int> styles;
    for (int k = 3; k + 1 < argc; ++k) {
      if (std::string(argv[k]) == "--styles") styles = ParseStyles(argv[k + 1]);
    }

    const std::vector<uint8_t> pd = ReadFile(FindModel(dir, {"pd", "predict_duration"}));
    const std::vector<uint8_t> pi = ReadFile(FindModel(dir, {"pi", "predict_intonation"}));
    const std::vector<uint8_t> d = ReadFile(FindModel(dir, {"d", "decode"}));

    if (styles.empty()) {
      // 指定が無ければ、モデルが持つ話者の数だけ「そのまま通す」表を作る。
      const int64_t count = SpeakerCount(pd);
      if (count <= 0) throw std::runtime_error("話者数が分かりません。--styles で指定してください");
      for (int64_t k = 0; k < count; ++k) styles.push_back(static_cast<int>(k));
      std::printf("話者埋め込みから話者数 %lld を読みました\n", static_cast<long long>(count));
    }

    // manifest.json
    std::string style_table;
    for (size_t k = 0; k < styles.size(); ++k) {
      if (k) style_table += ", ";
      style_table += json::Quote(std::to_string(styles[k])) + ": " + std::to_string(styles[k]);
    }
    std::string uuid = MakeUuid({&pd, &pi, &d});
    for (int k = 3; k + 1 < argc; ++k) {
      if (std::string(argv[k]) == "--id") uuid = argv[k + 1];
    }

    const std::string manifest =
        "{\n"
        "  \"vvm_format_version\": 1,\n"
        "  \"manifest_version\": \"0.0.0\",\n"
        "  \"id\": \"" + uuid + "\",\n"
        "  \"metas_filename\": \"metas.json\",\n"
        "  \"talk\": {\n"
        "    \"predict_duration\": { \"filename\": \"predict_duration.onnx\", \"type\": \"onnx\" },\n"
        "    \"predict_intonation\": { \"filename\": \"predict_intonation.onnx\", \"type\": \"onnx\" },\n"
        "    \"decode\": { \"filename\": \"decode.onnx\", \"type\": \"onnx\" },\n"
        "    \"style_id_to_inner_voice_id\": { " + style_table + " }\n"
        "  }\n"
        "}\n";

    // metas.json (話者名は分からないので連番の仮名)
    std::string metas = "[\n";
    for (size_t k = 0; k < styles.size(); ++k) {
      const std::string id = std::to_string(styles[k]);
      metas += "  {\n"
               "    \"name\": \"speaker" + id + "\",\n"
               "    \"speaker_uuid\": \"00000000-0000-0000-0000-" +
               std::string(12 - std::min<size_t>(12, id.size()), '0') + id + "\",\n"
               "    \"styles\": [ { \"id\": " + id + ", \"name\": \"style" + id + "\" } ],\n"
               "    \"version\": \"0.0.0\"\n"
               "  }";
      metas += (k + 1 < styles.size()) ? ",\n" : "\n";
    }
    metas += "]\n";

    zip::Write(out.u8string(), {
                                   {"manifest.json", ToBytes(manifest)},
                                   {"metas.json", ToBytes(metas)},
                                   {"predict_duration.onnx", pd},
                                   {"predict_intonation.onnx", pi},
                                   {"decode.onnx", d},
                               });

    std::printf("書き出しました: %s (%.1f MB, スタイル %zu 個)\n",
                fs::absolute(out).u8string().c_str(),
                static_cast<double>(fs::file_size(out)) / (1024.0 * 1024.0), styles.size());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[エラー] %s\n", e.what());
    return 1;
  }
  return 0;
}
