// 自前エンジンの出力を固定入力で吐き出す道具。ONNX Runtime 版と突き合わせて
// 数値が合っているかを確かめるために使う。
//
//   engine_check <ONNX のディレクトリ> <出力ディレクトリ>
//
// pd.bin / pi.bin / d.bin に float32 の生データを書く。
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "onnx/runtime.h"

namespace fs = std::filesystem;

namespace {

// ONNX Runtime 版と同じ値を使う。意味のある読みである必要はない。
constexpr int kNumPhonemes = 45;

std::vector<int64_t> PhonemeList() { return {0, 23, 7, 28, 30, 4, 21, 10, 40, 0}; }

struct IntonationInput {
  std::vector<int64_t> vowels{0, 7, 30, 21, 40, 0};
  std::vector<int64_t> consonants{-1, 23, 28, -1, 35, -1};
  std::vector<int64_t> start_accent{0, 1, 0, 0, 0, 0};
  std::vector<int64_t> end_accent{0, 0, 1, 0, 0, 0};
  std::vector<int64_t> start_phrase{0, 1, 0, 0, 0, 0};
  std::vector<int64_t> end_phrase{0, 0, 0, 0, 1, 0};
};

constexpr int64_t kDecodeFrames = 60;

std::vector<float> DecodeF0() {
  std::vector<float> f0(kDecodeFrames);
  for (int64_t k = 0; k < kDecodeFrames; ++k) {
    f0[k] = (k % 10 == 0) ? 0.f : 5.f + 0.01f * static_cast<float>(k);
  }
  return f0;
}

std::vector<float> DecodePhoneme() {
  std::vector<float> phoneme(kDecodeFrames * kNumPhonemes, 0.f);
  for (int64_t k = 0; k < kDecodeFrames; ++k) {
    phoneme[k * kNumPhonemes + (k * 7) % kNumPhonemes] = 1.f;
  }
  return phoneme;
}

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

void Dump(const fs::path& path, const onnx::Tensor& t) {
  std::vector<float> values(t.size());
  for (size_t k = 0; k < values.size(); ++k) values[k] = t.AsFloat(k);

  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));

  double sum = 0.0;
  for (const float v : values) sum += v;
  std::printf("  %-8s %8zu 個  合計 %+.6f  先頭 %+.6f %+.6f\n", path.filename().string().c_str(),
              values.size(), sum, values.empty() ? 0.f : values[0],
              values.size() > 1 ? values[1] : 0.f);
}

fs::path FindModel(const fs::path& dir, std::initializer_list<const char*> names) {
  for (const char* name : names) {
    const fs::path path = dir / (std::string(name) + ".onnx");
    if (fs::is_regular_file(path)) return path;
  }
  throw std::runtime_error(dir.u8string() + " にモデルが足りません");
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  std::system("chcp 65001 > nul");
#endif
  const fs::path model_dir = fs::u8path(argc > 1 ? argv[1] : VV_MODEL_DIR);
  const fs::path out_dir = fs::u8path(argc > 2 ? argv[2] : ".");
  fs::create_directories(out_dir);

  try {
    const int64_t speaker = 3;

    const onnx::Session pd = onnx::Session::FromFile(FindModel(model_dir, {"pd", "predict_duration"}).u8string());
    const std::vector<int64_t> phonemes = PhonemeList();
    Dump(out_dir / "pd.bin",
         pd.Run({{"phoneme_list", IntTensor(phonemes, {static_cast<int64_t>(phonemes.size())})},
                 {"speaker_id", IntTensor({speaker}, {1})}})
             .at(0));

    const onnx::Session pi = onnx::Session::FromFile(FindModel(model_dir, {"pi", "predict_intonation"}).u8string());
    const IntonationInput in;
    const auto n = static_cast<int64_t>(in.vowels.size());
    Dump(out_dir / "pi.bin", pi.Run({
                                        {"length", IntTensor({n}, {})},
                                        {"vowel_phoneme_list", IntTensor(in.vowels, {n})},
                                        {"consonant_phoneme_list", IntTensor(in.consonants, {n})},
                                        {"start_accent_list", IntTensor(in.start_accent, {n})},
                                        {"end_accent_list", IntTensor(in.end_accent, {n})},
                                        {"start_accent_phrase_list", IntTensor(in.start_phrase, {n})},
                                        {"end_accent_phrase_list", IntTensor(in.end_phrase, {n})},
                                        {"speaker_id", IntTensor({speaker}, {1})},
                                    })
                                 .at(0));

    const onnx::Session d = onnx::Session::FromFile(FindModel(model_dir, {"d", "decode"}).u8string());
    Dump(out_dir / "d.bin",
         d.Run({{"f0", FloatTensor(DecodeF0(), {kDecodeFrames, 1})},
                {"phoneme", FloatTensor(DecodePhoneme(), {kDecodeFrames, kNumPhonemes})},
                {"speaker_id", IntTensor({speaker}, {1})}})
             .at(0));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[エラー] %s\n", e.what());
    return 1;
  }
  return 0;
}
