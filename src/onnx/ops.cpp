#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#ifndef VV_NO_THREADS
#include <thread>
#endif

namespace onnx {
namespace ops {
namespace {

[[maybe_unused]] int g_threads = 0;  // 0 = ハードウェア並列数から決める

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error(message); }

// 出力の線形インデックスに対して、a と b の線形インデックスを渡す。
// 同形・スカラー相手はよく出るので専用の道を通す。
template <typename Fn>
void BroadcastLoop(const std::vector<int64_t>& out_shape, const std::vector<int64_t>& a_shape,
                   const std::vector<int64_t>& b_shape, Fn&& fn) {
  int64_t total = 1;
  for (const int64_t d : out_shape) total *= d;

  int64_t a_total = 1;
  for (const int64_t d : a_shape) a_total *= d;
  int64_t b_total = 1;
  for (const int64_t d : b_shape) b_total *= d;

  // 要素数が出力とちょうど同じか 1 のときだけ、添字をそのまま使える。
  // 「3 要素を 30 要素に広げる」ような場合は下の一般形に落とす。
  const bool a_direct = (a_total == total);
  const bool b_direct = (b_total == total);
  if ((a_direct || a_total == 1) && (b_direct || b_total == 1)) {
    for (int64_t k = 0; k < total; ++k) fn(k, a_direct ? k : 0, b_direct ? k : 0);
    return;
  }

  const int rank = static_cast<int>(out_shape.size());
  const std::vector<int64_t> a_row = RowMajorStrides(a_shape);
  const std::vector<int64_t> b_row = RowMajorStrides(b_shape);
  std::vector<int64_t> a_stride(rank, 0), b_stride(rank, 0);
  const int a_off = rank - static_cast<int>(a_shape.size());
  const int b_off = rank - static_cast<int>(b_shape.size());
  for (int axis = 0; axis < rank; ++axis) {
    const int ja = axis - a_off;
    const int jb = axis - b_off;
    if (ja >= 0 && a_shape[ja] != 1) a_stride[axis] = a_row[ja];
    if (jb >= 0 && b_shape[jb] != 1) b_stride[axis] = b_row[jb];
  }

  std::vector<int64_t> counter(rank, 0);
  int64_t ia = 0, ib = 0;
  for (int64_t k = 0; k < total; ++k) {
    fn(k, ia, ib);
    for (int axis = rank - 1; axis >= 0; --axis) {
      ia += a_stride[axis];
      ib += b_stride[axis];
      if (++counter[axis] < out_shape[axis]) break;
      ia -= a_stride[axis] * out_shape[axis];
      ib -= b_stride[axis] * out_shape[axis];
      counter[axis] = 0;
    }
  }
}

DType BinaryResultType(const Tensor& a, const Tensor& b, BinaryOp op) {
  switch (op) {
    case BinaryOp::kEqual:
    case BinaryOp::kGreater:
    case BinaryOp::kLess:
    case BinaryOp::kAnd:
    case BinaryOp::kOr:
      return DType::kBool;
    default: break;
  }
  if (a.IsInt() && b.IsInt()) {
    return (a.dtype == DType::kInt64 || b.dtype == DType::kInt64) ? DType::kInt64 : DType::kInt32;
  }
  return DType::kFloat;
}

}  // namespace

// ---- 形状ユーティリティ -----------------------------------------------------

std::vector<int64_t> RowMajorStrides(const std::vector<int64_t>& shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (int k = static_cast<int>(shape.size()) - 2; k >= 0; --k) {
    strides[k] = strides[k + 1] * shape[k + 1];
  }
  return strides;
}

int64_t NormalizeAxis(int64_t axis, int64_t rank, const char* op) {
  const int64_t normalized = axis < 0 ? axis + rank : axis;
  if (normalized < 0 || normalized >= std::max<int64_t>(rank, 1)) {
    Fail(std::string(op) + ": 軸 " + std::to_string(axis) + " は範囲外です (rank=" +
         std::to_string(rank) + ")");
  }
  return normalized;
}

std::vector<int64_t> BroadcastShape(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
  const size_t rank = std::max(a.size(), b.size());
  std::vector<int64_t> out(rank, 1);
  for (size_t k = 0; k < rank; ++k) {
    const int64_t da = k < rank - a.size() ? 1 : a[k - (rank - a.size())];
    const int64_t db = k < rank - b.size() ? 1 : b[k - (rank - b.size())];
    if (da != db && da != 1 && db != 1) {
      Fail("ブロードキャストできません: " + ShapeString(a) + " と " + ShapeString(b));
    }
    out[k] = std::max(da, db);
  }
  return out;
}

// ---- 要素ごとの演算 ---------------------------------------------------------

namespace {

// 大きいテンソルだけ並列にする。小さいうちはスレッドを起こす方が高くつく。
constexpr int64_t kParallelThreshold = 1 << 15;

template <typename Fn>
void MaybeParallel(int64_t count, Fn&& body) {
  if (count < kParallelThreshold) {
    body(0, count);
    return;
  }
  ParallelFor(count, body);
}

// float 同士の四則演算。要素ごとに型を見に行かない分だけ速い。
template <typename Op>
void FloatElementwise(const float* a, bool a_scalar, const float* b, bool b_scalar, float* out,
                      int64_t count, Op op) {
  MaybeParallel(count, [&](int64_t lo, int64_t hi) {
    if (b_scalar) {
      const float y = b[0];
      for (int64_t k = lo; k < hi; ++k) out[k] = op(a[k], y);
    } else if (a_scalar) {
      const float x = a[0];
      for (int64_t k = lo; k < hi; ++k) out[k] = op(x, b[k]);
    } else {
      for (int64_t k = lo; k < hi; ++k) out[k] = op(a[k], b[k]);
    }
  });
}

}  // namespace

Tensor Binary(const Tensor& a, const Tensor& b, BinaryOp op) {
  Tensor out;
  out.Alloc(BinaryResultType(a, b, op), BroadcastShape(a.shape, b.shape));

  // 一番よく通る「float 同士、同じ形かどちらかがスカラー」を先に片付ける。
  // decode の Add / Mul / Div がここに集まる。
  if (!a.IsInt() && !b.IsInt() && !out.IsInt()) {
    const int64_t count = out.numel();
    const bool a_direct = a.numel() == count;
    const bool b_direct = b.numel() == count;
    const bool a_scalar = a.numel() == 1;
    const bool b_scalar = b.numel() == 1;
    if ((a_direct || a_scalar) && (b_direct || b_scalar)) {
      const float* pa = a.f.data();
      const float* pb = b.f.data();
      float* po = out.f.data();
      switch (op) {
        case BinaryOp::kAdd:
          FloatElementwise(pa, a_scalar, pb, b_scalar, po, count,
                           [](float x, float y) { return x + y; });
          return out;
        case BinaryOp::kSub:
          FloatElementwise(pa, a_scalar, pb, b_scalar, po, count,
                           [](float x, float y) { return x - y; });
          return out;
        case BinaryOp::kMul:
          FloatElementwise(pa, a_scalar, pb, b_scalar, po, count,
                           [](float x, float y) { return x * y; });
          return out;
        case BinaryOp::kDiv:
          FloatElementwise(pa, a_scalar, pb, b_scalar, po, count,
                           [](float x, float y) { return x / y; });
          return out;
        default: break;  // Pow と比較演算は下の一般形へ
      }
    }
  }

  const bool int_math = a.IsInt() && b.IsInt();
  if (int_math) {
    const int64_t* pa = a.i.data();
    const int64_t* pb = b.i.data();
    BroadcastLoop(out.shape, a.shape, b.shape, [&](int64_t k, int64_t ia, int64_t ib) {
      const int64_t x = pa[ia], y = pb[ib];
      int64_t v = 0;
      switch (op) {
        case BinaryOp::kAdd: v = x + y; break;
        case BinaryOp::kSub: v = x - y; break;
        case BinaryOp::kMul: v = x * y; break;
        case BinaryOp::kDiv:
          if (y == 0) Fail("Div: 整数のゼロ除算です");
          v = x / y;
          break;
        case BinaryOp::kPow: v = static_cast<int64_t>(std::llround(std::pow(
                                 static_cast<double>(x), static_cast<double>(y)))); break;
        case BinaryOp::kEqual: v = (x == y); break;
        case BinaryOp::kGreater: v = (x > y); break;
        case BinaryOp::kLess: v = (x < y); break;
        case BinaryOp::kAnd: v = (x != 0 && y != 0); break;
        case BinaryOp::kOr: v = (x != 0 || y != 0); break;
      }
      out.i[k] = v;
    });
    return out;
  }

  BroadcastLoop(out.shape, a.shape, b.shape, [&](int64_t k, int64_t ia, int64_t ib) {
    const float x = a.AsFloat(static_cast<size_t>(ia));
    const float y = b.AsFloat(static_cast<size_t>(ib));
    switch (op) {
      case BinaryOp::kAdd: out.f[k] = x + y; break;
      case BinaryOp::kSub: out.f[k] = x - y; break;
      case BinaryOp::kMul: out.f[k] = x * y; break;
      case BinaryOp::kDiv: out.f[k] = x / y; break;
      case BinaryOp::kPow: out.f[k] = std::pow(x, y); break;
      case BinaryOp::kEqual: out.i[k] = (x == y); break;
      case BinaryOp::kGreater: out.i[k] = (x > y); break;
      case BinaryOp::kLess: out.i[k] = (x < y); break;
      case BinaryOp::kAnd: out.i[k] = (x != 0.f && y != 0.f); break;
      case BinaryOp::kOr: out.i[k] = (x != 0.f || y != 0.f); break;
    }
  });
  return out;
}

Tensor Unary(const Tensor& x, UnaryOp op) {
  Tensor out;
  if (op == UnaryOp::kNot) {
    out.Alloc(DType::kBool, x.shape);
    for (size_t k = 0; k < x.size(); ++k) out.i[k] = x.AsInt(k) == 0;
    return out;
  }
  out.Alloc(x.IsInt() && (op == UnaryOp::kNeg || op == UnaryOp::kAbs) ? x.dtype : DType::kFloat,
            x.shape);
  for (size_t k = 0; k < x.size(); ++k) {
    if (out.IsInt()) {
      const int64_t v = x.i[k];
      out.i[k] = (op == UnaryOp::kNeg) ? -v : std::abs(v);
      continue;
    }
    const float v = x.AsFloat(k);
    switch (op) {
      case UnaryOp::kSqrt: out.f[k] = std::sqrt(v); break;
      case UnaryOp::kSigmoid: out.f[k] = 1.f / (1.f + std::exp(-v)); break;
      case UnaryOp::kTanh: out.f[k] = std::tanh(v); break;
      case UnaryOp::kRelu: out.f[k] = v > 0.f ? v : 0.f; break;
      case UnaryOp::kSin: out.f[k] = std::sin(v); break;
      case UnaryOp::kCos: out.f[k] = std::cos(v); break;
      case UnaryOp::kExp: out.f[k] = std::exp(v); break;
      case UnaryOp::kLog: out.f[k] = std::log(v); break;
      case UnaryOp::kNeg: out.f[k] = -v; break;
      case UnaryOp::kAbs: out.f[k] = std::abs(v); break;
      case UnaryOp::kFloor: out.f[k] = std::floor(v); break;
      case UnaryOp::kCeil: out.f[k] = std::ceil(v); break;
      case UnaryOp::kReciprocal: out.f[k] = 1.f / v; break;
      case UnaryOp::kNot: break;  // 上で処理済み
    }
  }
  return out;
}

Tensor LeakyRelu(const Tensor& x, float alpha) {
  Tensor out;
  out.Alloc(DType::kFloat, x.shape);
  if (x.IsInt()) {
    for (size_t k = 0; k < x.size(); ++k) {
      const float v = x.AsFloat(k);
      out.f[k] = v >= 0.f ? v : alpha * v;
    }
    return out;
  }
  // decode では 69 回呼ばれて全部大きいので、並列にする価値がある。
  const float* src = x.f.data();
  float* dst = out.f.data();
  MaybeParallel(out.numel(), [&](int64_t lo, int64_t hi) {
    for (int64_t k = lo; k < hi; ++k) {
      const float v = src[k];
      dst[k] = v >= 0.f ? v : alpha * v;
    }
  });
  return out;
}

Tensor Clip(const Tensor& x, float lo, float hi) {
  Tensor out;
  out.Alloc(DType::kFloat, x.shape);
  for (size_t k = 0; k < x.size(); ++k) out.f[k] = std::min(std::max(x.AsFloat(k), lo), hi);
  return out;
}

Tensor Where(const Tensor& cond, const Tensor& a, const Tensor& b) {
  const std::vector<int64_t> shape =
      BroadcastShape(cond.shape, BroadcastShape(a.shape, b.shape));

  // まず a と b を出力形状に合わせてから、条件で選ぶ。
  Tensor pick_a = Expand(a, shape);
  Tensor pick_b = Expand(b, shape);
  Tensor pick_c = Expand(cond, shape);

  Tensor out;
  out.Alloc(pick_a.dtype, shape);
  for (size_t k = 0; k < out.size(); ++k) {
    const bool take_a = pick_c.AsInt(k) != 0;
    if (out.IsInt()) out.i[k] = take_a ? pick_a.AsInt(k) : pick_b.AsInt(k);
    else out.f[k] = take_a ? pick_a.AsFloat(k) : pick_b.AsFloat(k);
  }
  return out;
}

Tensor Cast(const Tensor& x, DType to) {
  Tensor out;
  out.Alloc(to, x.shape);
  const bool to_bool = (to == DType::kBool);
  for (size_t k = 0; k < x.size(); ++k) {
    if (out.IsInt()) {
      out.i[k] = to_bool ? (x.IsInt() ? (x.i[k] != 0) : (x.f[k] != 0.f))
                         : (x.IsInt() ? x.i[k] : static_cast<int64_t>(x.f[k]));
    } else {
      out.f[k] = x.AsFloat(k);
    }
  }
  return out;
}

// ---- 形を変える演算 ---------------------------------------------------------

Tensor Reshape(const Tensor& x, const std::vector<int64_t>& shape, bool allow_zero) {
  std::vector<int64_t> dims(shape.begin(), shape.end());
  int64_t known = 1;
  int minus_one = -1;
  for (size_t k = 0; k < dims.size(); ++k) {
    if (dims[k] == 0 && !allow_zero) {
      if (k >= x.shape.size()) Fail("Reshape: 0 に対応する入力の軸がありません");
      dims[k] = x.shape[k];
    }
    if (dims[k] == -1) {
      if (minus_one >= 0) Fail("Reshape: -1 が 2 つ以上あります");
      minus_one = static_cast<int>(k);
    } else {
      known *= dims[k];
    }
  }
  if (minus_one >= 0) {
    if (known == 0) Fail("Reshape: -1 の大きさを決められません");
    dims[minus_one] = x.numel() / known;
    known *= dims[minus_one];
  }
  if (known != x.numel()) {
    Fail("Reshape: 要素数が合いません " + ShapeString(x.shape) + " -> " + ShapeString(dims));
  }
  Tensor out = x;
  out.name.clear();
  out.shape = dims;
  return out;
}

Tensor Transpose(const Tensor& x, std::vector<int64_t> perm) {
  const int rank = x.rank();
  if (perm.empty()) {
    perm.resize(rank);
    for (int k = 0; k < rank; ++k) perm[k] = rank - 1 - k;
  }
  if (static_cast<int>(perm.size()) != rank) Fail("Transpose: perm の長さが rank と違います");

  std::vector<int64_t> out_shape(rank);
  for (int k = 0; k < rank; ++k) out_shape[k] = x.shape[perm[k]];

  Tensor out;
  out.Alloc(x.dtype, out_shape);
  if (out.size() == 0) return out;

  const std::vector<int64_t> in_strides = RowMajorStrides(x.shape);
  std::vector<int64_t> step(rank);
  for (int k = 0; k < rank; ++k) step[k] = in_strides[perm[k]];

  std::vector<int64_t> counter(rank, 0);
  int64_t src = 0;
  for (size_t k = 0; k < out.size(); ++k) {
    if (out.IsInt()) out.i[k] = x.i[src];
    else out.f[k] = x.f[src];
    for (int axis = rank - 1; axis >= 0; --axis) {
      src += step[axis];
      if (++counter[axis] < out_shape[axis]) break;
      src -= step[axis] * out_shape[axis];
      counter[axis] = 0;
    }
  }
  return out;
}

Tensor Unsqueeze(const Tensor& x, std::vector<int64_t> axes) {
  const int64_t out_rank = x.rank() + static_cast<int64_t>(axes.size());
  for (int64_t& a : axes) a = NormalizeAxis(a, out_rank, "Unsqueeze");
  std::sort(axes.begin(), axes.end());

  std::vector<int64_t> dims;
  dims.reserve(static_cast<size_t>(out_rank));
  size_t next = 0;
  size_t src = 0;
  for (int64_t k = 0; k < out_rank; ++k) {
    if (next < axes.size() && axes[next] == k) {
      dims.push_back(1);
      ++next;
    } else {
      dims.push_back(x.shape[src++]);
    }
  }
  Tensor out = x;
  out.name.clear();
  out.shape = dims;
  return out;
}

Tensor Squeeze(const Tensor& x, std::vector<int64_t> axes) {
  std::vector<int64_t> dims;
  if (axes.empty()) {
    for (const int64_t d : x.shape) {
      if (d != 1) dims.push_back(d);
    }
  } else {
    for (int64_t& a : axes) a = NormalizeAxis(a, x.rank(), "Squeeze");
    for (int k = 0; k < x.rank(); ++k) {
      if (std::find(axes.begin(), axes.end(), k) == axes.end()) dims.push_back(x.shape[k]);
      else if (x.shape[k] != 1) Fail("Squeeze: 長さ 1 でない軸は落とせません");
    }
  }
  Tensor out = x;
  out.name.clear();
  out.shape = dims;
  return out;
}

Tensor Expand(const Tensor& x, const std::vector<int64_t>& shape) {
  const std::vector<int64_t> out_shape = BroadcastShape(x.shape, shape);
  if (out_shape == x.shape) return x;

  Tensor out;
  out.Alloc(x.dtype, out_shape);
  const std::vector<int64_t> ones(out_shape.size(), 1);
  BroadcastLoop(out_shape, x.shape, ones, [&](int64_t k, int64_t ix, int64_t) {
    if (out.IsInt()) out.i[k] = x.i[ix];
    else out.f[k] = x.f[ix];
  });
  return out;
}

Tensor Concat(const std::vector<const Tensor*>& inputs, int64_t axis) {
  if (inputs.empty()) Fail("Concat: 入力がありません");
  const Tensor& first = *inputs[0];
  axis = NormalizeAxis(axis, first.rank(), "Concat");

  std::vector<int64_t> out_shape = first.shape;
  out_shape[axis] = 0;
  for (const Tensor* t : inputs) {
    if (t->rank() != first.rank()) Fail("Concat: rank が揃っていません");
    out_shape[axis] += t->shape[axis];
  }

  Tensor out;
  out.Alloc(first.dtype, out_shape);

  // axis より外側をブロック、内側を 1 要素の塊として扱う。
  int64_t outer = 1;
  for (int64_t k = 0; k < axis; ++k) outer *= out_shape[k];
  int64_t inner = 1;
  for (size_t k = axis + 1; k < out_shape.size(); ++k) inner *= out_shape[k];

  int64_t written = 0;
  for (const Tensor* t : inputs) {
    const int64_t chunk = t->shape[axis] * inner;
    for (int64_t o = 0; o < outer; ++o) {
      const int64_t dst = o * out_shape[axis] * inner + written;
      const int64_t src = o * chunk;
      if (out.IsInt()) std::copy_n(t->i.begin() + src, chunk, out.i.begin() + dst);
      else std::copy_n(t->f.begin() + src, chunk, out.f.begin() + dst);
    }
    written += chunk;
  }
  return out;
}

std::vector<Tensor> Split(const Tensor& x, int64_t axis, const std::vector<int64_t>& sizes,
                          size_t num_outputs) {
  axis = NormalizeAxis(axis, x.rank(), "Split");
  const int64_t total = x.shape[axis];

  std::vector<int64_t> parts = sizes;
  if (parts.empty()) {
    if (num_outputs == 0) Fail("Split: 分割数が分かりません");
    if (total % static_cast<int64_t>(num_outputs) != 0) {
      Fail("Split: " + std::to_string(total) + " を " + std::to_string(num_outputs) +
           " 等分できません");
    }
    parts.assign(num_outputs, total / static_cast<int64_t>(num_outputs));
  }

  int64_t outer = 1;
  for (int64_t k = 0; k < axis; ++k) outer *= x.shape[k];
  int64_t inner = 1;
  for (size_t k = axis + 1; k < x.shape.size(); ++k) inner *= x.shape[k];

  std::vector<Tensor> outs;
  int64_t offset = 0;
  for (const int64_t part : parts) {
    std::vector<int64_t> dims = x.shape;
    dims[axis] = part;
    Tensor out;
    out.Alloc(x.dtype, dims);
    for (int64_t o = 0; o < outer; ++o) {
      const int64_t src = o * total * inner + offset * inner;
      const int64_t dst = o * part * inner;
      if (out.IsInt()) std::copy_n(x.i.begin() + src, part * inner, out.i.begin() + dst);
      else std::copy_n(x.f.begin() + src, part * inner, out.f.begin() + dst);
    }
    offset += part;
    outs.push_back(std::move(out));
  }
  return outs;
}

Tensor Slice(const Tensor& x, const std::vector<int64_t>& starts, const std::vector<int64_t>& ends,
             std::vector<int64_t> axes, std::vector<int64_t> steps) {
  const int rank = x.rank();
  if (axes.empty()) {
    axes.resize(starts.size());
    std::iota(axes.begin(), axes.end(), 0);
  }
  if (steps.empty()) steps.assign(starts.size(), 1);
  if (starts.size() != ends.size() || starts.size() != axes.size() ||
      starts.size() != steps.size()) {
    Fail("Slice: starts / ends / axes / steps の長さが揃っていません");
  }

  // 軸ごとの [開始, 個数, 刻み] を作る。触らない軸は全体。
  std::vector<int64_t> begin(rank, 0), count(x.shape), step(rank, 1);
  for (size_t k = 0; k < axes.size(); ++k) {
    const int64_t axis = NormalizeAxis(axes[k], rank, "Slice");
    const int64_t dim = x.shape[axis];
    const int64_t s = steps[k];
    if (s == 0) Fail("Slice: steps に 0 は使えません");

    int64_t lo = starts[k], hi = ends[k];
    if (lo < 0) lo += dim;
    if (hi < 0) hi += dim;
    if (s > 0) {
      lo = std::min(std::max<int64_t>(lo, 0), dim);
      hi = std::min(std::max<int64_t>(hi, 0), dim);
      count[axis] = std::max<int64_t>(0, (hi - lo + s - 1) / s);
    } else {
      lo = std::min(std::max<int64_t>(lo, 0), dim - 1);
      hi = std::min(std::max<int64_t>(hi, -1), dim - 1);
      count[axis] = std::max<int64_t>(0, (hi - lo + s + 1) / s);
    }
    begin[axis] = lo;
    step[axis] = s;
  }

  Tensor out;
  out.Alloc(x.dtype, count);
  if (out.size() == 0) return out;

  const std::vector<int64_t> in_strides = RowMajorStrides(x.shape);
  int64_t src0 = 0;
  for (int k = 0; k < rank; ++k) src0 += begin[k] * in_strides[k];

  std::vector<int64_t> counter(rank, 0);
  int64_t src = src0;
  for (size_t k = 0; k < out.size(); ++k) {
    if (out.IsInt()) out.i[k] = x.i[src];
    else out.f[k] = x.f[src];
    for (int axis = rank - 1; axis >= 0; --axis) {
      src += step[axis] * in_strides[axis];
      if (++counter[axis] < count[axis]) break;
      src -= step[axis] * in_strides[axis] * count[axis];
      counter[axis] = 0;
    }
  }
  return out;
}

Tensor Gather(const Tensor& data, const Tensor& indices, int64_t axis) {
  axis = NormalizeAxis(axis, data.rank(), "Gather");
  const int64_t dim = data.shape[axis];

  std::vector<int64_t> out_shape;
  for (int64_t k = 0; k < axis; ++k) out_shape.push_back(data.shape[k]);
  for (const int64_t d : indices.shape) out_shape.push_back(d);
  for (size_t k = axis + 1; k < data.shape.size(); ++k) out_shape.push_back(data.shape[k]);

  Tensor out;
  out.Alloc(data.dtype, out_shape);

  int64_t outer = 1;
  for (int64_t k = 0; k < axis; ++k) outer *= data.shape[k];
  int64_t inner = 1;
  for (size_t k = axis + 1; k < data.shape.size(); ++k) inner *= data.shape[k];
  const int64_t num_index = indices.numel();

  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t n = 0; n < num_index; ++n) {
      int64_t index = indices.AsInt(static_cast<size_t>(n));
      if (index < 0) index += dim;
      if (index < 0 || index >= dim) {
        Fail("Gather: 添字 " + std::to_string(index) + " が範囲外です (軸の長さ " +
             std::to_string(dim) + ")");
      }
      const int64_t src = (o * dim + index) * inner;
      const int64_t dst = (o * num_index + n) * inner;
      if (out.IsInt()) std::copy_n(data.i.begin() + src, inner, out.i.begin() + dst);
      else std::copy_n(data.f.begin() + src, inner, out.f.begin() + dst);
    }
  }
  return out;
}

Tensor ScatterND(const Tensor& data, const Tensor& indices, const Tensor& updates) {
  Tensor out = data;
  out.name.clear();

  if (indices.rank() == 0) Fail("ScatterND: indices が空です");
  const int64_t depth = indices.shape.back();
  if (depth > data.rank()) Fail("ScatterND: indices の最後の軸が data の rank を超えています");

  const int64_t num_update = indices.numel() / depth;
  int64_t block = 1;  // 1 回の更新で書き込む要素数
  for (size_t k = static_cast<size_t>(depth); k < data.shape.size(); ++k) block *= data.shape[k];

  const std::vector<int64_t> strides = RowMajorStrides(data.shape);
  for (int64_t n = 0; n < num_update; ++n) {
    int64_t offset = 0;
    for (int64_t d = 0; d < depth; ++d) {
      int64_t index = indices.AsInt(static_cast<size_t>(n * depth + d));
      if (index < 0) index += data.shape[d];
      if (index < 0 || index >= data.shape[d]) Fail("ScatterND: 添字が範囲外です");
      offset += index * strides[d];
    }
    for (int64_t k = 0; k < block; ++k) {
      if (out.IsInt()) out.i[offset + k] = updates.AsInt(static_cast<size_t>(n * block + k));
      else out.f[offset + k] = updates.AsFloat(static_cast<size_t>(n * block + k));
    }
  }
  return out;
}

Tensor ConstantOfShape(const Tensor& shape, const Tensor& value) {
  std::vector<int64_t> dims;
  for (size_t k = 0; k < shape.size(); ++k) dims.push_back(shape.AsInt(k));

  Tensor out;
  out.Alloc(value.dtype, dims);
  if (value.size() == 0) return out;  // 既定は 0
  if (out.IsInt()) std::fill(out.i.begin(), out.i.end(), value.AsInt(0));
  else std::fill(out.f.begin(), out.f.end(), value.AsFloat(0));
  return out;
}

Tensor Range(const Tensor& start, const Tensor& limit, const Tensor& delta) {
  Tensor out;
  if (start.IsInt() && limit.IsInt() && delta.IsInt()) {
    const int64_t s = start.AsInt(0), e = limit.AsInt(0), d = delta.AsInt(0);
    if (d == 0) Fail("Range: delta が 0 です");
    const int64_t n = std::max<int64_t>(0, (e - s + d - (d > 0 ? 1 : -1)) / d);
    out.Alloc(DType::kInt64, {n});
    for (int64_t k = 0; k < n; ++k) out.i[k] = s + k * d;
    return out;
  }
  const float s = start.AsFloat(0), e = limit.AsFloat(0), d = delta.AsFloat(0);
  if (d == 0.f) Fail("Range: delta が 0 です");
  const auto n = static_cast<int64_t>(std::max(0.f, std::ceil((e - s) / d)));
  out.Alloc(DType::kFloat, {n});
  for (int64_t k = 0; k < n; ++k) out.f[k] = s + static_cast<float>(k) * d;
  return out;
}

Tensor Tile(const Tensor& x, const Tensor& repeats) {
  std::vector<int64_t> out_shape(x.shape);
  for (size_t k = 0; k < out_shape.size(); ++k) out_shape[k] *= repeats.AsInt(k);

  Tensor out;
  out.Alloc(x.dtype, out_shape);
  const int rank = x.rank();
  const std::vector<int64_t> in_strides = RowMajorStrides(x.shape);

  std::vector<int64_t> counter(rank, 0);
  for (size_t k = 0; k < out.size(); ++k) {
    int64_t src = 0;
    for (int axis = 0; axis < rank; ++axis) src += (counter[axis] % x.shape[axis]) * in_strides[axis];
    if (out.IsInt()) out.i[k] = x.i[src];
    else out.f[k] = x.f[src];
    for (int axis = rank - 1; axis >= 0; --axis) {
      if (++counter[axis] < out_shape[axis]) break;
      counter[axis] = 0;
    }
  }
  return out;
}

// ---- 集約 -------------------------------------------------------------------

namespace {

// axes の軸をまとめて畳む。合成関数 (accumulate) と後処理 (finish) を渡す。
Tensor ReduceCommon(const Tensor& x, std::vector<int64_t> axes, bool keepdims, bool is_max) {
  const int rank = x.rank();
  if (axes.empty()) {
    axes.resize(rank);
    std::iota(axes.begin(), axes.end(), 0);
  }
  std::vector<bool> reduced(rank, false);
  for (int64_t a : axes) reduced[NormalizeAxis(a, rank, "Reduce")] = true;

  std::vector<int64_t> out_shape;
  for (int k = 0; k < rank; ++k) {
    if (reduced[k]) {
      if (keepdims) out_shape.push_back(1);
    } else {
      out_shape.push_back(x.shape[k]);
    }
  }

  Tensor out;
  out.Alloc(DType::kFloat, out_shape);
  if (is_max) std::fill(out.f.begin(), out.f.end(), -std::numeric_limits<float>::infinity());

  // 入力の線形インデックスから、出力の線形インデックスを引くための係数。
  std::vector<int64_t> out_stride_of_axis(rank, 0);
  {
    std::vector<int64_t> kept;
    for (int k = 0; k < rank; ++k) {
      if (!reduced[k]) kept.push_back(x.shape[k]);
    }
    const std::vector<int64_t> kept_strides = RowMajorStrides(kept);
    size_t next = 0;
    for (int k = 0; k < rank; ++k) {
      if (!reduced[k]) out_stride_of_axis[k] = kept_strides[next++];
    }
  }

  std::vector<int64_t> counter(rank, 0);
  int64_t dst = 0;
  for (size_t k = 0; k < x.size(); ++k) {
    const float v = x.AsFloat(k);
    if (is_max) out.f[dst] = std::max(out.f[dst], v);
    else out.f[dst] += v;
    for (int axis = rank - 1; axis >= 0; --axis) {
      dst += out_stride_of_axis[axis];
      if (++counter[axis] < x.shape[axis]) break;
      dst -= out_stride_of_axis[axis] * x.shape[axis];
      counter[axis] = 0;
    }
  }
  return out;
}

}  // namespace

Tensor ReduceSum(const Tensor& x, std::vector<int64_t> axes, bool keepdims) {
  return ReduceCommon(x, std::move(axes), keepdims, /*is_max=*/false);
}

Tensor ReduceMax(const Tensor& x, std::vector<int64_t> axes, bool keepdims) {
  return ReduceCommon(x, std::move(axes), keepdims, /*is_max=*/true);
}

Tensor ReduceMean(const Tensor& x, std::vector<int64_t> axes, bool keepdims) {
  Tensor out = ReduceCommon(x, axes, keepdims, /*is_max=*/false);
  const int64_t count = out.numel() == 0 ? 1 : x.numel() / out.numel();
  const float scale = 1.f / static_cast<float>(count);
  for (float& v : out.f) v *= scale;
  return out;
}

Tensor Softmax(const Tensor& x, int64_t axis, bool legacy_coerce) {
  const int rank = x.rank();
  axis = NormalizeAxis(axis, rank, "Softmax");

  // opset 13 未満は [axis より前, axis 以降] の 2 次元にまとめてから計算する。
  // 13 以降は axis の軸だけで正規化する。
  int64_t rows = 1, cols = 1, inner = 1;
  for (int64_t k = 0; k < axis; ++k) rows *= x.shape[k];
  if (legacy_coerce) {
    for (int64_t k = axis; k < rank; ++k) cols *= x.shape[k];
  } else {
    cols = x.shape[axis];
    for (int64_t k = axis + 1; k < rank; ++k) inner *= x.shape[k];
    rows *= inner;
  }

  Tensor out;
  out.Alloc(DType::kFloat, x.shape);

  const int64_t row_count = legacy_coerce ? rows : (x.numel() / std::max<int64_t>(cols, 1));
  for (int64_t r = 0; r < row_count; ++r) {
    // legacy: 行は連続。13 以降: axis の軸は inner ごとに飛ぶ。
    const int64_t base = legacy_coerce ? r * cols : (r / inner) * cols * inner + (r % inner);
    const int64_t step = legacy_coerce ? 1 : inner;

    float max_value = -std::numeric_limits<float>::infinity();
    for (int64_t c = 0; c < cols; ++c) max_value = std::max(max_value, x.AsFloat(base + c * step));
    float sum = 0.f;
    for (int64_t c = 0; c < cols; ++c) {
      const float e = std::exp(x.AsFloat(base + c * step) - max_value);
      out.f[base + c * step] = e;
      sum += e;
    }
    const float scale = 1.f / sum;
    for (int64_t c = 0; c < cols; ++c) out.f[base + c * step] *= scale;
  }
  return out;
}

// ---- 行列積 -----------------------------------------------------------------

Tensor MatMul(const Tensor& a, const Tensor& b) {
  // 整数行列積は VOICEVOX のモデルには出てこないが、来たら float に寄せて計算する。
  if (a.IsInt() || b.IsInt()) {
    return MatMul(a.IsInt() ? Cast(a, DType::kFloat) : a,
                  b.IsInt() ? Cast(b, DType::kFloat) : b);
  }

  // 1 次元入力は前後に 1 を足して 2 次元にし、結果から取り除く。
  std::vector<int64_t> a_shape = a.shape, b_shape = b.shape;
  const bool a_vector = a_shape.size() == 1;
  const bool b_vector = b_shape.size() == 1;
  if (a_vector) a_shape.insert(a_shape.begin(), 1);
  if (b_vector) b_shape.push_back(1);
  if (a_shape.size() < 2 || b_shape.size() < 2) Fail("MatMul: スカラーは掛けられません");

  const int64_t m = a_shape[a_shape.size() - 2];
  const int64_t k = a_shape.back();
  const int64_t k2 = b_shape[b_shape.size() - 2];
  const int64_t n = b_shape.back();
  if (k != k2) {
    Fail("MatMul: 内側の次元が違います " + ShapeString(a.shape) + " x " + ShapeString(b.shape));
  }

  // バッチ次元はブロードキャストする。
  const std::vector<int64_t> a_batch(a_shape.begin(), a_shape.end() - 2);
  const std::vector<int64_t> b_batch(b_shape.begin(), b_shape.end() - 2);
  const std::vector<int64_t> batch = BroadcastShape(a_batch, b_batch);

  std::vector<int64_t> out_shape = batch;
  out_shape.push_back(m);
  out_shape.push_back(n);

  Tensor out;
  out.Alloc(DType::kFloat, out_shape);

  int64_t batch_count = 1;
  for (const int64_t d : batch) batch_count *= d;

  // バッチ添字 -> それぞれの行列の先頭位置。
  std::vector<int64_t> a_offsets(batch_count, 0), b_offsets(batch_count, 0);
  BroadcastLoop(batch, a_batch, b_batch, [&](int64_t idx, int64_t ia, int64_t ib) {
    a_offsets[idx] = ia * m * k;
    b_offsets[idx] = ib * k * n;
  });

  ParallelFor(batch_count, [&](int64_t lo, int64_t hi) {
    for (int64_t bi = lo; bi < hi; ++bi) {
      const float* pa = a.f.data() + a_offsets[bi];
      const float* pb = b.f.data() + b_offsets[bi];
      float* po = out.f.data() + bi * m * n;
      for (int64_t i = 0; i < m; ++i) {
        float* row = po + i * n;
        for (int64_t kk = 0; kk < k; ++kk) {
          const float av = pa[i * k + kk];
          if (av == 0.f) continue;
          const float* brow = pb + kk * n;
          for (int64_t j = 0; j < n; ++j) row[j] += av * brow[j];
        }
      }
    }
  });

  if (a_vector) out.shape.erase(out.shape.end() - 2);
  if (b_vector) out.shape.pop_back();
  return out;
}

// ---- 畳み込み ---------------------------------------------------------------

namespace {

// auto_pad を pads に直す。VOICEVOX のモデルは NOTSET だけだが、一応対応する。
void ResolvePads(const ConvParams& p, int64_t in_length, int64_t kernel, int64_t stride,
                 int64_t dilation, int64_t* pad_begin, int64_t* pad_end) {
  if (p.auto_pad == "NOTSET" || p.auto_pad.empty()) {
    *pad_begin = p.pads.size() > 0 ? p.pads[0] : 0;
    *pad_end = p.pads.size() > 1 ? p.pads[1] : *pad_begin;
    return;
  }
  if (p.auto_pad == "VALID") {
    *pad_begin = *pad_end = 0;
    return;
  }
  const int64_t out_length = (in_length + stride - 1) / stride;
  const int64_t needed =
      std::max<int64_t>(0, (out_length - 1) * stride + dilation * (kernel - 1) + 1 - in_length);
  if (p.auto_pad == "SAME_UPPER") {
    *pad_begin = needed / 2;
    *pad_end = needed - *pad_begin;
  } else {  // SAME_LOWER
    *pad_end = needed / 2;
    *pad_begin = needed - *pad_end;
  }
}

}  // namespace

Tensor Conv1D(const Tensor& x, const Tensor& w, const Tensor* b, const ConvParams& p) {
  if (x.rank() != 3 || w.rank() != 3) {
    Fail("Conv: 1 次元の畳み込みだけ実装しています (入力 " + ShapeString(x.shape) + ")");
  }
  const int64_t batch = x.shape[0], in_ch = x.shape[1], in_len = x.shape[2];
  const int64_t out_ch = w.shape[0], group_in_ch = w.shape[1], kernel = w.shape[2];
  const int64_t group = p.group;
  const int64_t stride = p.strides.empty() ? 1 : p.strides[0];
  const int64_t dilation = p.dilations.empty() ? 1 : p.dilations[0];

  if (group_in_ch * group != in_ch) Fail("Conv: 入力チャンネル数と重みが合いません");
  if (out_ch % group != 0) Fail("Conv: 出力チャンネル数が group で割り切れません");

  int64_t pad_begin = 0, pad_end = 0;
  ResolvePads(p, in_len, kernel, stride, dilation, &pad_begin, &pad_end);
  const int64_t out_len =
      (in_len + pad_begin + pad_end - dilation * (kernel - 1) - 1) / stride + 1;
  if (out_len <= 0) Fail("Conv: 出力長が 0 以下になりました");

  Tensor out;
  out.Alloc(DType::kFloat, {batch, out_ch, out_len});
  const int64_t out_per_group = out_ch / group;

  // 長さ方向をタイルに切る。HiFi-GAN の後ろの層は長さが 10 万を超えるので、
  // 出力チャンネルだけで割ると入力を毎回キャッシュ外から読み直すことになる。
  // (ic と k を回す順番は変えていないので、結果はビット単位で同じ。)
  const int64_t tile = std::min<int64_t>(out_len, 4096);
  const int64_t tiles = (out_len + tile - 1) / tile;

  ParallelFor(batch * tiles * out_ch, [&](int64_t lo, int64_t hi) {
    for (int64_t idx = lo; idx < hi; ++idx) {
      const int64_t oc = idx % out_ch;
      const int64_t rest = idx / out_ch;
      const int64_t ti = rest % tiles;
      const int64_t n = rest / tiles;
      const int64_t begin = ti * tile;
      const int64_t end = std::min(begin + tile, out_len);
      const int64_t gi = oc / out_per_group;

      float* dst = out.f.data() + (n * out_ch + oc) * out_len;
      std::fill(dst + begin, dst + end, b ? b->f[oc] : 0.f);

      for (int64_t ic = 0; ic < group_in_ch; ++ic) {
        const float* src = x.f.data() + (n * in_ch + gi * group_in_ch + ic) * in_len;
        const float* weight = w.f.data() + (oc * group_in_ch + ic) * kernel;
        for (int64_t k = 0; k < kernel; ++k) {
          const float wv = weight[k];
          if (wv == 0.f) continue;
          // dst[o] += wv * src[o * stride + offset] となる o の範囲を先に出す。
          const int64_t offset = k * dilation - pad_begin;
          int64_t first = offset >= 0 ? 0 : (-offset + stride - 1) / stride;
          int64_t last = (in_len - offset + stride - 1) / stride;
          first = std::max(first, begin);
          last = std::min(last, end);
          if (stride == 1) {
            const float* s = src + offset;
            for (int64_t o = first; o < last; ++o) dst[o] += wv * s[o];
          } else {
            for (int64_t o = first; o < last; ++o) dst[o] += wv * src[o * stride + offset];
          }
        }
      }
    }
  });
  return out;
}

Tensor ConvTranspose1D(const Tensor& x, const Tensor& w, const Tensor* b, const ConvParams& p) {
  if (x.rank() != 3 || w.rank() != 3) Fail("ConvTranspose: 1 次元の入力だけ実装しています");
  const int64_t batch = x.shape[0], in_ch = x.shape[1], in_len = x.shape[2];
  const int64_t group_out_ch = w.shape[1], kernel = w.shape[2];
  const int64_t group = p.group;
  const int64_t out_ch = group_out_ch * group;
  const int64_t stride = p.strides.empty() ? 1 : p.strides[0];
  const int64_t dilation = p.dilations.empty() ? 1 : p.dilations[0];
  const int64_t extra = p.output_padding.empty() ? 0 : p.output_padding[0];

  if (w.shape[0] != in_ch) Fail("ConvTranspose: 入力チャンネル数と重みが合いません");
  if (in_ch % group != 0) Fail("ConvTranspose: 入力チャンネル数が group で割り切れません");

  int64_t pad_begin = p.pads.size() > 0 ? p.pads[0] : 0;
  int64_t pad_end = p.pads.size() > 1 ? p.pads[1] : pad_begin;
  const int64_t out_len =
      stride * (in_len - 1) + dilation * (kernel - 1) + 1 + extra - pad_begin - pad_end;
  if (out_len <= 0) Fail("ConvTranspose: 出力長が 0 以下になりました");

  Tensor out;
  out.Alloc(DType::kFloat, {batch, out_ch, out_len});
  const int64_t group_in_ch = in_ch / group;

  ParallelFor(batch * out_ch, [&](int64_t lo, int64_t hi) {
    for (int64_t idx = lo; idx < hi; ++idx) {
      const int64_t n = idx / out_ch;
      const int64_t oc = idx % out_ch;
      const int64_t gi = oc / group_out_ch;
      const int64_t oc_in_group = oc % group_out_ch;

      float* dst = out.f.data() + idx * out_len;
      std::fill_n(dst, out_len, b ? b->f[oc] : 0.f);

      for (int64_t ic = 0; ic < group_in_ch; ++ic) {
        const int64_t channel = gi * group_in_ch + ic;
        const float* src = x.f.data() + (n * in_ch + channel) * in_len;
        const float* weight = w.f.data() + (channel * group_out_ch + oc_in_group) * kernel;
        for (int64_t k = 0; k < kernel; ++k) {
          const float wv = weight[k];
          if (wv == 0.f) continue;
          const int64_t offset = k * dilation - pad_begin;
          // 出力位置 o = l * stride + offset が [0, out_len) に入る l の範囲。
          int64_t first = offset >= 0 ? 0 : (-offset + stride - 1) / stride;
          int64_t last = (out_len - offset + stride - 1) / stride;
          first = std::max<int64_t>(first, 0);
          last = std::min(last, in_len);
          for (int64_t l = first; l < last; ++l) dst[l * stride + offset] += wv * src[l];
        }
      }
    }
  });
  return out;
}

// ---- GRU --------------------------------------------------------------------

GruResult GRU(const Tensor& x, const Tensor& w, const Tensor& r, const Tensor* b,
              const Tensor* initial_h, int64_t hidden_size, const std::string& direction,
              bool linear_before_reset) {
  if (x.rank() != 3) Fail("GRU: 入力は [seq, batch, input] である必要があります");
  const int64_t seq = x.shape[0], batch = x.shape[1], input_size = x.shape[2];
  const int64_t num_dir = (direction == "bidirectional") ? 2 : 1;
  const bool reverse_only = (direction == "reverse");
  const int64_t gates = 3 * hidden_size;

  Tensor y, y_h;
  y.Alloc(DType::kFloat, {seq, num_dir, batch, hidden_size});
  y_h.Alloc(DType::kFloat, {num_dir, batch, hidden_size});

  std::vector<float> hidden(static_cast<size_t>(batch * hidden_size));
  std::vector<float> gate_x(static_cast<size_t>(batch * gates));
  std::vector<float> gate_h(static_cast<size_t>(batch * gates));

  for (int64_t dir = 0; dir < num_dir; ++dir) {
    const bool backward = reverse_only || dir == 1;
    const float* wd = w.f.data() + dir * gates * input_size;
    const float* rd = r.f.data() + dir * gates * hidden_size;
    const float* bd = b ? b->f.data() + dir * 6 * hidden_size : nullptr;

    if (initial_h && initial_h->size() > 0) {
      std::copy_n(initial_h->f.begin() + dir * batch * hidden_size, hidden.size(), hidden.begin());
    } else {
      std::fill(hidden.begin(), hidden.end(), 0.f);
    }

    for (int64_t step = 0; step < seq; ++step) {
      const int64_t t = backward ? seq - 1 - step : step;
      const float* xt = x.f.data() + t * batch * input_size;

      // 入力側 (W) と 1 つ前の隠れ状態側 (R) を別々に作る。
      std::fill(gate_x.begin(), gate_x.end(), 0.f);
      std::fill(gate_h.begin(), gate_h.end(), 0.f);
      for (int64_t n = 0; n < batch; ++n) {
        for (int64_t g = 0; g < gates; ++g) {
          float sum = 0.f;
          const float* wrow = wd + g * input_size;
          const float* xrow = xt + n * input_size;
          for (int64_t k = 0; k < input_size; ++k) sum += wrow[k] * xrow[k];
          gate_x[n * gates + g] = sum;

          float sum_h = 0.f;
          const float* rrow = rd + g * hidden_size;
          const float* hrow = hidden.data() + n * hidden_size;
          for (int64_t k = 0; k < hidden_size; ++k) sum_h += rrow[k] * hrow[k];
          gate_h[n * gates + g] = sum_h;
        }
      }

      for (int64_t n = 0; n < batch; ++n) {
        float* h = hidden.data() + n * hidden_size;
        for (int64_t j = 0; j < hidden_size; ++j) {
          // ゲートの並びは z (update), r (reset), h (候補)。
          const int64_t iz = n * gates + j;
          const int64_t ir = n * gates + hidden_size + j;
          const int64_t ih = n * gates + 2 * hidden_size + j;

          const float wbz = bd ? bd[j] : 0.f;
          const float wbr = bd ? bd[hidden_size + j] : 0.f;
          const float wbh = bd ? bd[2 * hidden_size + j] : 0.f;
          const float rbz = bd ? bd[3 * hidden_size + j] : 0.f;
          const float rbr = bd ? bd[4 * hidden_size + j] : 0.f;
          const float rbh = bd ? bd[5 * hidden_size + j] : 0.f;

          const float zt = 1.f / (1.f + std::exp(-(gate_x[iz] + gate_h[iz] + wbz + rbz)));
          const float rt = 1.f / (1.f + std::exp(-(gate_x[ir] + gate_h[ir] + wbr + rbr)));
          // linear_before_reset = 1 なら R h に先にバイアスを足してから r を掛ける。
          const float candidate =
              linear_before_reset
                  ? std::tanh(gate_x[ih] + wbh + rt * (gate_h[ih] + rbh))
                  : std::tanh(gate_x[ih] + wbh + rt * gate_h[ih] + rbh);
          h[j] = (1.f - zt) * candidate + zt * h[j];
        }
      }

      // Y[t][dir][batch][hidden]
      std::copy_n(hidden.begin(), hidden.size(),
                  y.f.begin() + ((t * num_dir + dir) * batch) * hidden_size);
    }
    std::copy_n(hidden.begin(), hidden.size(), y_h.f.begin() + dir * batch * hidden_size);
  }
  return {std::move(y), std::move(y_h)};
}

// ---- 並列実行 ---------------------------------------------------------------

void SetThreadCount(int threads) { g_threads = threads; }

#ifdef VV_NO_THREADS

// WASM 向け。スレッドを作らず、全部その場で回す。
int ThreadCount() { return 1; }

void ParallelFor(int64_t count, const std::function<void(int64_t, int64_t)>& body) {
  body(0, count);
}

#else

int ThreadCount() {
  if (g_threads > 0) return g_threads;
  const unsigned hardware = std::thread::hardware_concurrency();
  return hardware == 0 ? 1 : static_cast<int>(hardware);
}

void ParallelFor(int64_t count, const std::function<void(int64_t, int64_t)>& body) {
  const int threads = static_cast<int>(
      std::min<int64_t>(ThreadCount(), std::max<int64_t>(count, 1)));
  if (threads <= 1 || count <= 1) {
    body(0, count);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(threads - 1));
  const int64_t chunk = (count + threads - 1) / threads;
  for (int t = 1; t < threads; ++t) {
    const int64_t lo = std::min(chunk * t, count);
    const int64_t hi = std::min(lo + chunk, count);
    if (lo >= hi) break;
    workers.emplace_back([&body, lo, hi] { body(lo, hi); });
  }
  body(0, std::min(chunk, count));
  for (std::thread& worker : workers) worker.join();
}

#endif  // VV_NO_THREADS

}  // namespace ops
}  // namespace onnx
