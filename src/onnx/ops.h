// ONNX の演算子カーネル。VOICEVOX の 3 モデル (predict_duration / predict_intonation /
// decode) に出てくる op だけを実装してある。
//
// Conv / ConvTranspose は 1 次元のみ。VOICEVOX のモデルは HiFi-GAN 系で、
// 畳み込みは全て 1D なので 2D 以上は要らない。
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "tensor.h"

namespace onnx {
namespace ops {

// ---- 形状ユーティリティ -----------------------------------------------------

// numpy 準拠のブロードキャスト後の形状。
std::vector<int64_t> BroadcastShape(const std::vector<int64_t>& a, const std::vector<int64_t>& b);
// 負の軸番号を正規化する。
int64_t NormalizeAxis(int64_t axis, int64_t rank, const char* op);
// 行優先のストライド。
std::vector<int64_t> RowMajorStrides(const std::vector<int64_t>& shape);

// ---- 要素ごとの演算 ---------------------------------------------------------

enum class BinaryOp { kAdd, kSub, kMul, kDiv, kPow, kEqual, kGreater, kLess, kAnd, kOr };
Tensor Binary(const Tensor& a, const Tensor& b, BinaryOp op);

enum class UnaryOp { kSqrt, kSigmoid, kTanh, kRelu, kSin, kCos, kExp, kLog, kNeg, kAbs, kNot,
                     kFloor, kCeil, kReciprocal };
Tensor Unary(const Tensor& x, UnaryOp op);
Tensor LeakyRelu(const Tensor& x, float alpha);
Tensor Clip(const Tensor& x, float lo, float hi);

Tensor Where(const Tensor& cond, const Tensor& a, const Tensor& b);
Tensor Cast(const Tensor& x, DType to);

// ---- 形を変える演算 ---------------------------------------------------------

Tensor Reshape(const Tensor& x, const std::vector<int64_t>& shape, bool allow_zero);
Tensor Transpose(const Tensor& x, std::vector<int64_t> perm);
Tensor Unsqueeze(const Tensor& x, std::vector<int64_t> axes);
Tensor Squeeze(const Tensor& x, std::vector<int64_t> axes);  // 空なら 1 の軸を全部落とす
Tensor Expand(const Tensor& x, const std::vector<int64_t>& shape);
Tensor Concat(const std::vector<const Tensor*>& inputs, int64_t axis);
std::vector<Tensor> Split(const Tensor& x, int64_t axis, const std::vector<int64_t>& sizes,
                          size_t num_outputs);
Tensor Slice(const Tensor& x, const std::vector<int64_t>& starts, const std::vector<int64_t>& ends,
             std::vector<int64_t> axes, std::vector<int64_t> steps);
Tensor Gather(const Tensor& data, const Tensor& indices, int64_t axis);
Tensor ScatterND(const Tensor& data, const Tensor& indices, const Tensor& updates);
Tensor ConstantOfShape(const Tensor& shape, const Tensor& value);
Tensor Range(const Tensor& start, const Tensor& limit, const Tensor& delta);
Tensor Tile(const Tensor& x, const Tensor& repeats);

// ---- 集約 -------------------------------------------------------------------

Tensor ReduceMean(const Tensor& x, std::vector<int64_t> axes, bool keepdims);
Tensor ReduceSum(const Tensor& x, std::vector<int64_t> axes, bool keepdims);
Tensor ReduceMax(const Tensor& x, std::vector<int64_t> axes, bool keepdims);
// opset 13 未満は「axis 以降を 1 本にまとめてから」の意味になる。
Tensor Softmax(const Tensor& x, int64_t axis, bool legacy_coerce);

// ---- 行列積・畳み込み -------------------------------------------------------

Tensor MatMul(const Tensor& a, const Tensor& b);

struct ConvParams {
  std::vector<int64_t> dilations{1};
  std::vector<int64_t> kernel_shape;
  std::vector<int64_t> pads{0, 0};
  std::vector<int64_t> strides{1};
  std::vector<int64_t> output_padding{0};
  int64_t group = 1;
  std::string auto_pad = "NOTSET";
};

// x[N,C,L] * w[M,C/g,K] (+ b[M]) -> [N,M,L']
Tensor Conv1D(const Tensor& x, const Tensor& w, const Tensor* b, const ConvParams& p);
// x[N,C,L] * w[C,M/g,K] (+ b[M]) -> [N,M,L']
Tensor ConvTranspose1D(const Tensor& x, const Tensor& w, const Tensor* b, const ConvParams& p);

// ONNX の GRU。linear_before_reset と bidirectional に対応する。
// Y[seq, dir, batch, hidden] と Y_h[dir, batch, hidden] を返す。
struct GruResult {
  Tensor y;
  Tensor y_h;
};
GruResult GRU(const Tensor& x, const Tensor& w, const Tensor& r, const Tensor* b,
              const Tensor* initial_h, int64_t hidden_size, const std::string& direction,
              bool linear_before_reset);

// ---- 並列実行 ---------------------------------------------------------------

// [0, count) を分割してワーカースレッドで回す。count が小さいときは直列に落ちる。
void ParallelFor(int64_t count, const std::function<void(int64_t, int64_t)>& body);
// 使用スレッド数。1 にすると全部直列になる (数値の再現性確認用)。
void SetThreadCount(int threads);
int ThreadCount();

}  // namespace ops
}  // namespace onnx
