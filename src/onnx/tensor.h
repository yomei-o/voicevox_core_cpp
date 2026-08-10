// 推論エンジンが扱う値。ONNX Runtime は使わないので、テンソルもここで定義する。
//
// 型は VOICEVOX の 3 モデルに出てくるものだけ (float / int64 / int32 / bool)。
// 実体は float 用と整数用の 2 本の vector に分けて持ち、dtype でどちらを使うか決める。
// bool も int64 に 0/1 で入れる。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace onnx {

// TensorProto.DataType のうち、このエンジンが読める分。
enum class DType : int32_t {
  kUndefined = 0,
  kFloat = 1,
  kInt8 = 3,
  kInt32 = 6,
  kInt64 = 7,
  kBool = 9,
  kDouble = 11,
};

const char* DTypeName(DType dtype);

// 整数系 (i に入る型) か。
inline bool IsIntDType(DType dtype) {
  return dtype == DType::kInt64 || dtype == DType::kInt32 || dtype == DType::kBool ||
         dtype == DType::kInt8;
}

struct Tensor {
  std::string name;  // initializer と Constant のときだけ入る
  DType dtype = DType::kFloat;
  std::vector<int64_t> shape;  // 空 = スカラー
  std::vector<float> f;
  std::vector<int64_t> i;

  bool IsInt() const { return IsIntDType(dtype); }

  int64_t numel() const {
    int64_t n = 1;
    for (const int64_t d : shape) n *= d;
    return n;
  }
  size_t size() const { return static_cast<size_t>(numel()); }
  int rank() const { return static_cast<int>(shape.size()); }

  // 型をまたいで読む。Cast を挟まずに済むので、形状計算まわりが短く書ける。
  float AsFloat(size_t k) const { return IsInt() ? static_cast<float>(i[k]) : f[k]; }
  int64_t AsInt(size_t k) const { return IsInt() ? i[k] : static_cast<int64_t>(f[k]); }

  // shape に合わせて実体を確保する (中身は 0)。
  void Alloc(DType type, std::vector<int64_t> dims) {
    dtype = type;
    shape = std::move(dims);
    const size_t n = size();
    if (IsInt()) {
      i.assign(n, 0);
      f.clear();
    } else {
      f.assign(n, 0.f);
      i.clear();
    }
  }

  // shape の要素をそのまま int64 の 1 次元テンソルにする (Shape 用)。
  static Tensor FromInts(std::vector<int64_t> values) {
    Tensor t;
    t.dtype = DType::kInt64;
    t.shape = {static_cast<int64_t>(values.size())};
    t.i = std::move(values);
    return t;
  }
  static Tensor Scalar(int64_t v) {
    Tensor t;
    t.dtype = DType::kInt64;
    t.i = {v};
    return t;
  }
  static Tensor Scalar(float v) {
    Tensor t;
    t.dtype = DType::kFloat;
    t.f = {v};
    return t;
  }
  static Tensor Bool(bool v) {
    Tensor t;
    t.dtype = DType::kBool;
    t.i = {v ? 1 : 0};
    return t;
  }
};

// グラフを流れる値。ONNX にはテンソル列 (sequence) 型もあり、
// predict_intonation が SplitToSequence / ConcatFromSequence で使っている。
struct Value {
  bool is_sequence = false;
  Tensor tensor;
  std::vector<Tensor> sequence;

  Value() = default;
  Value(Tensor t) : tensor(std::move(t)) {}  // NOLINT(google-explicit-constructor)
};

// 形状を "[1, 45, 3]" のように文字列にする (エラーメッセージ用)。
std::string ShapeString(const std::vector<int64_t>& shape);

}  // namespace onnx
