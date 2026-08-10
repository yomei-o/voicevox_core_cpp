#include "runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "ops.h"

namespace onnx {
namespace {

using ops::BinaryOp;
using ops::UnaryOp;

// 名前 -> 値。親をたどれる。Loop の本体グラフから外側の値を参照するために使う
// (ONNX ではこれを「外側スコープの値」と呼ぶ)。
struct Scope {
  const Scope* parent = nullptr;
  std::unordered_map<std::string, Value> values;

  const Value* Find(const std::string& name) const {
    for (const Scope* s = this; s != nullptr; s = s->parent) {
      const auto it = s->values.find(name);
      if (it != s->values.end()) return &it->second;
    }
    return nullptr;
  }
};

[[noreturn]] void Fail(const std::string& message) { throw ExecutionError(message); }

// 環境変数 VV_ONNX_TRACE=1 で、ノードごとの出力を 1 行ずつ表示する。
// ONNX Runtime の結果と突き合わせて、どこから食い違うかを探すためのもの。
bool TraceEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("VV_ONNX_TRACE");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  }();
  return enabled;
}

// 環境変数 VV_ONNX_PROFILE=1 で、演算子ごとの合計時間を最後に表示する。
bool ProfileEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("VV_ONNX_PROFILE");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  }();
  return enabled;
}

struct OpCost {
  double seconds = 0.0;
  int calls = 0;
};

void PrintProfile(const std::map<std::string, OpCost>& costs) {
  std::vector<std::pair<std::string, OpCost>> sorted(costs.begin(), costs.end());
  std::sort(sorted.begin(), sorted.end(),
            [](const auto& a, const auto& b) { return a.second.seconds > b.second.seconds; });
  double total = 0.0;
  for (const auto& [op, cost] : sorted) total += cost.seconds;

  std::fprintf(stderr, "--- 演算子ごとの時間 (合計 %.3f 秒) ---\n", total);
  for (const auto& [op, cost] : sorted) {
    if (cost.seconds < total * 0.001) continue;
    std::fprintf(stderr, "  %-18s %7.3f 秒  %5.1f%%  %d 回\n", op.c_str(), cost.seconds,
                 100.0 * cost.seconds / (total > 0 ? total : 1), cost.calls);
  }
}

void TraceValue(const std::string& op, const std::string& name, const Value& value) {
  if (value.is_sequence) {
    std::fprintf(stderr, "%-20s %-28s sequence(%zu)\n", op.c_str(), name.c_str(),
                 value.sequence.size());
    return;
  }
  const Tensor& t = value.tensor;
  double sum = 0.0;
  for (size_t k = 0; k < t.size(); ++k) sum += t.AsFloat(k);
  std::fprintf(stderr, "%-20s %-28s %-8s %-22s sum=%+.6f first=%+.6f\n", op.c_str(), name.c_str(),
               DTypeName(t.dtype), ShapeString(t.shape).c_str(), sum,
               t.size() ? t.AsFloat(0) : 0.f);
}

std::vector<int64_t> ToInts(const Tensor& t) {
  std::vector<int64_t> out(t.size());
  for (size_t k = 0; k < t.size(); ++k) out[k] = t.AsInt(k);
  return out;
}

class Interpreter {
 public:
  explicit Interpreter(int64_t opset) : opset_(opset) {}

  void RunGraph(const Graph& graph, Scope& scope) {
    // このグラフが持つ初期値。外側に同名があれば入れ直さない。
    for (const Tensor& init : graph.initializers) {
      if (!scope.Find(init.name)) scope.values[init.name] = Value(init);
    }

    // 最後に使われるノード位置を数えておき、通り過ぎたら捨てる。
    // decode は中間テンソルが大きいので、これが無いとメモリを食い潰す。
    std::unordered_map<std::string, size_t> last_use;
    for (size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const std::string& name : graph.nodes[k].input) {
        if (!name.empty()) last_use[name] = k;
      }
    }
    std::unordered_set<std::string> keep;
    for (const ValueInfo& out : graph.outputs) keep.insert(out.name);

    for (size_t k = 0; k < graph.nodes.size(); ++k) {
      const Node& node = graph.nodes[k];
      const auto started = std::chrono::steady_clock::now();
      try {
        RunNode(node, scope);
      } catch (const std::exception& e) {
        Fail("ノード " + (node.name.empty() ? node.op_type : node.name) + " (" + node.op_type +
             ") で失敗: " + e.what());
      }
      if (ProfileEnabled()) {
        OpCost& cost = costs_[node.op_type];
        cost.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        ++cost.calls;
      }
      if (TraceEnabled()) {
        for (const std::string& name : node.output) {
          if (name.empty()) continue;
          if (const Value* v = scope.Find(name)) TraceValue(node.op_type, name, *v);
        }
      }
      for (const std::string& name : node.input) {
        if (name.empty() || keep.count(name)) continue;
        const auto it = last_use.find(name);
        if (it != last_use.end() && it->second == k) scope.values.erase(name);
      }
    }
  }

  const std::map<std::string, OpCost>& costs() const { return costs_; }

 private:
  int64_t opset_;
  std::map<std::string, OpCost> costs_;

  const Value& Value_(const Scope& scope, const std::string& name) const {
    const Value* v = scope.Find(name);
    if (!v) Fail("値 '" + name + "' がまだ計算されていません");
    return *v;
  }

  const Tensor& In(const Scope& scope, const Node& node, size_t index) const {
    if (!node.HasInput(index)) {
      Fail(node.op_type + ": " + std::to_string(index) + " 番目の入力がありません");
    }
    const Value& v = Value_(scope, node.input[index]);
    if (v.is_sequence) Fail(node.op_type + ": テンソルが必要な位置にシーケンスが来ました");
    return v.tensor;
  }

  const Tensor* Optional(const Scope& scope, const Node& node, size_t index) const {
    return node.HasInput(index) ? &In(scope, node, index) : nullptr;
  }

  void Set(Scope& scope, const Node& node, size_t index, Value value) const {
    if (index >= node.output.size() || node.output[index].empty()) return;
    scope.values[node.output[index]] = std::move(value);
  }

  // axes は opset 13 で属性から入力に移った。両方見る。
  std::vector<int64_t> AxesOf(const Scope& scope, const Node& node, size_t input_index) const {
    if (node.HasInput(input_index)) return ToInts(In(scope, node, input_index));
    return node.AttrInts("axes");
  }

  ops::ConvParams ConvParamsOf(const Node& node, const Tensor& w) const {
    ops::ConvParams p;
    p.kernel_shape = node.AttrInts("kernel_shape", {w.shape.back()});
    p.dilations = node.AttrInts("dilations", {1});
    p.strides = node.AttrInts("strides", {1});
    p.pads = node.AttrInts("pads", {0, 0});
    p.output_padding = node.AttrInts("output_padding", {0});
    p.group = node.AttrInt("group", 1);
    p.auto_pad = node.AttrString("auto_pad", "NOTSET");
    return p;
  }

  void RunNode(const Node& node, Scope& scope);
  void RunLoop(const Node& node, Scope& scope);
  void RunIf(const Node& node, Scope& scope);
};

void Interpreter::RunNode(const Node& node, Scope& scope) {
  const std::string& op = node.op_type;

  // ---- 要素ごと ----
  static const std::unordered_map<std::string, BinaryOp> kBinary = {
      {"Add", BinaryOp::kAdd},     {"Sub", BinaryOp::kSub},   {"Mul", BinaryOp::kMul},
      {"Div", BinaryOp::kDiv},     {"Pow", BinaryOp::kPow},   {"Equal", BinaryOp::kEqual},
      {"Greater", BinaryOp::kGreater}, {"Less", BinaryOp::kLess}, {"And", BinaryOp::kAnd},
      {"Or", BinaryOp::kOr},
  };
  if (const auto it = kBinary.find(op); it != kBinary.end()) {
    Set(scope, node, 0, ops::Binary(In(scope, node, 0), In(scope, node, 1), it->second));
    return;
  }

  static const std::unordered_map<std::string, UnaryOp> kUnary = {
      {"Sqrt", UnaryOp::kSqrt},   {"Sigmoid", UnaryOp::kSigmoid}, {"Tanh", UnaryOp::kTanh},
      {"Relu", UnaryOp::kRelu},   {"Sin", UnaryOp::kSin},         {"Cos", UnaryOp::kCos},
      {"Exp", UnaryOp::kExp},     {"Log", UnaryOp::kLog},         {"Neg", UnaryOp::kNeg},
      {"Abs", UnaryOp::kAbs},     {"Not", UnaryOp::kNot},         {"Floor", UnaryOp::kFloor},
      {"Ceil", UnaryOp::kCeil},   {"Reciprocal", UnaryOp::kReciprocal},
  };
  if (const auto it = kUnary.find(op); it != kUnary.end()) {
    Set(scope, node, 0, ops::Unary(In(scope, node, 0), it->second));
    return;
  }

  if (op == "LeakyRelu") {
    Set(scope, node, 0, ops::LeakyRelu(In(scope, node, 0), node.AttrFloat("alpha", 0.01f)));
    return;
  }
  if (op == "Clip") {
    const Tensor* lo = Optional(scope, node, 1);
    const Tensor* hi = Optional(scope, node, 2);
    Set(scope, node, 0,
        ops::Clip(In(scope, node, 0), lo ? lo->AsFloat(0) : -3.4e38f, hi ? hi->AsFloat(0) : 3.4e38f));
    return;
  }
  if (op == "Where") {
    Set(scope, node, 0,
        ops::Where(In(scope, node, 0), In(scope, node, 1), In(scope, node, 2)));
    return;
  }
  if (op == "Cast") {
    Set(scope, node, 0,
        ops::Cast(In(scope, node, 0), static_cast<DType>(node.AttrInt("to", 1))));
    return;
  }
  if (op == "Identity") {
    Set(scope, node, 0, Value_(scope, node.input[0]));
    return;
  }
  if (op == "Constant") {
    if (const Attribute* a = node.Attr("value")) Set(scope, node, 0, a->t);
    else if (const Attribute* f = node.Attr("value_float")) Set(scope, node, 0, Tensor::Scalar(f->f));
    else if (const Attribute* i = node.Attr("value_int")) Set(scope, node, 0, Tensor::Scalar(i->i));
    else if (const Attribute* v = node.Attr("value_ints")) Set(scope, node, 0, Tensor::FromInts(v->ints));
    else Fail("Constant: value 属性がありません");
    return;
  }

  // ---- 形 ----
  if (op == "Shape") {
    Set(scope, node, 0, Tensor::FromInts(In(scope, node, 0).shape));
    return;
  }
  if (op == "Reshape") {
    Set(scope, node, 0, ops::Reshape(In(scope, node, 0), ToInts(In(scope, node, 1)),
                                     node.AttrInt("allowzero", 0) != 0));
    return;
  }
  if (op == "Transpose") {
    Set(scope, node, 0, ops::Transpose(In(scope, node, 0), node.AttrInts("perm")));
    return;
  }
  if (op == "Unsqueeze") {
    Set(scope, node, 0, ops::Unsqueeze(In(scope, node, 0), AxesOf(scope, node, 1)));
    return;
  }
  if (op == "Squeeze") {
    Set(scope, node, 0, ops::Squeeze(In(scope, node, 0), AxesOf(scope, node, 1)));
    return;
  }
  if (op == "Expand") {
    Set(scope, node, 0, ops::Expand(In(scope, node, 0), ToInts(In(scope, node, 1))));
    return;
  }
  if (op == "Concat") {
    std::vector<const Tensor*> inputs;
    for (size_t k = 0; k < node.input.size(); ++k) inputs.push_back(&In(scope, node, k));
    Set(scope, node, 0, ops::Concat(inputs, node.AttrInt("axis", 0)));
    return;
  }
  if (op == "Split") {
    std::vector<int64_t> sizes = node.AttrInts("split");
    if (node.HasInput(1)) sizes = ToInts(In(scope, node, 1));
    std::vector<Tensor> parts =
        ops::Split(In(scope, node, 0), node.AttrInt("axis", 0), sizes, node.output.size());
    for (size_t k = 0; k < parts.size(); ++k) Set(scope, node, k, std::move(parts[k]));
    return;
  }
  if (op == "Slice") {
    if (node.input.size() >= 3) {
      Set(scope, node, 0,
          ops::Slice(In(scope, node, 0), ToInts(In(scope, node, 1)), ToInts(In(scope, node, 2)),
                     node.HasInput(3) ? ToInts(In(scope, node, 3)) : std::vector<int64_t>{},
                     node.HasInput(4) ? ToInts(In(scope, node, 4)) : std::vector<int64_t>{}));
    } else {  // opset 9 以前は属性で渡ってくる
      Set(scope, node, 0,
          ops::Slice(In(scope, node, 0), node.AttrInts("starts"), node.AttrInts("ends"),
                     node.AttrInts("axes"), {}));
    }
    return;
  }
  if (op == "Gather") {
    Set(scope, node, 0,
        ops::Gather(In(scope, node, 0), In(scope, node, 1), node.AttrInt("axis", 0)));
    return;
  }
  if (op == "ScatterND") {
    Set(scope, node, 0,
        ops::ScatterND(In(scope, node, 0), In(scope, node, 1), In(scope, node, 2)));
    return;
  }
  if (op == "ConstantOfShape") {
    const Attribute* value = node.Attr("value");
    Set(scope, node, 0,
        ops::ConstantOfShape(In(scope, node, 0), value ? value->t : Tensor::Scalar(0.f)));
    return;
  }
  if (op == "Range") {
    Set(scope, node, 0,
        ops::Range(In(scope, node, 0), In(scope, node, 1), In(scope, node, 2)));
    return;
  }
  if (op == "Tile") {
    Set(scope, node, 0, ops::Tile(In(scope, node, 0), In(scope, node, 1)));
    return;
  }

  // ---- 集約 ----
  if (op == "ReduceMean" || op == "ReduceSum" || op == "ReduceMax") {
    const std::vector<int64_t> axes = AxesOf(scope, node, 1);
    const bool keepdims = node.AttrInt("keepdims", 1) != 0;
    const Tensor& x = In(scope, node, 0);
    Tensor out = (op == "ReduceMean")  ? ops::ReduceMean(x, axes, keepdims)
                 : (op == "ReduceSum") ? ops::ReduceSum(x, axes, keepdims)
                                       : ops::ReduceMax(x, axes, keepdims);
    Set(scope, node, 0, std::move(out));
    return;
  }
  if (op == "Softmax") {
    const int64_t axis = node.AttrInt("axis", opset_ >= 13 ? -1 : 1);
    Set(scope, node, 0, ops::Softmax(In(scope, node, 0), axis, opset_ < 13));
    return;
  }

  // ---- 行列積・畳み込み ----
  if (op == "MatMul") {
    Set(scope, node, 0, ops::MatMul(In(scope, node, 0), In(scope, node, 1)));
    return;
  }
  if (op == "Conv" || op == "ConvTranspose") {
    const Tensor& x = In(scope, node, 0);
    const Tensor& w = In(scope, node, 1);
    const Tensor* b = Optional(scope, node, 2);
    const ops::ConvParams p = ConvParamsOf(node, w);
    Set(scope, node, 0,
        op == "Conv" ? ops::Conv1D(x, w, b, p) : ops::ConvTranspose1D(x, w, b, p));
    return;
  }
  if (op == "GRU") {
    if (node.HasInput(4)) Fail("GRU: sequence_lens には未対応です");
    ops::GruResult result =
        ops::GRU(In(scope, node, 0), In(scope, node, 1), In(scope, node, 2),
                 Optional(scope, node, 3), Optional(scope, node, 5),
                 node.AttrInt("hidden_size", 0), node.AttrString("direction", "forward"),
                 node.AttrInt("linear_before_reset", 0) != 0);
    Set(scope, node, 0, std::move(result.y));
    Set(scope, node, 1, std::move(result.y_h));
    return;
  }

  // ---- シーケンス ----
  if (op == "SplitToSequence") {
    const Tensor& x = In(scope, node, 0);
    const int64_t axis = ops::NormalizeAxis(node.AttrInt("axis", 0), x.rank(), "SplitToSequence");
    const bool keepdims = node.AttrInt("keepdims", 1) != 0;

    std::vector<int64_t> sizes;
    bool scalar_split = false;
    if (node.HasInput(1)) {
      const Tensor& split = In(scope, node, 1);
      if (split.rank() == 0) {
        scalar_split = true;
        const int64_t chunk = split.AsInt(0);
        for (int64_t left = x.shape[axis]; left > 0; left -= chunk) sizes.push_back(std::min(chunk, left));
      } else {
        sizes = ToInts(split);
      }
    } else {
      sizes.assign(static_cast<size_t>(x.shape[axis]), 1);
    }

    Value out;
    out.is_sequence = true;
    out.sequence = ops::Split(x, axis, sizes, sizes.size());
    // split を渡さなかったときだけ keepdims が効く。
    if (!keepdims && !node.HasInput(1) && !scalar_split) {
      for (Tensor& part : out.sequence) part = ops::Squeeze(part, {axis});
    }
    Set(scope, node, 0, std::move(out));
    return;
  }
  if (op == "ConcatFromSequence") {
    const Value& seq = Value_(scope, node.input[0]);
    if (!seq.is_sequence) Fail("ConcatFromSequence: シーケンスではありません");
    if (seq.sequence.empty()) Fail("ConcatFromSequence: シーケンスが空です");

    const int64_t axis = node.AttrInt("axis", 0);
    const bool new_axis = node.AttrInt("new_axis", 0) != 0;

    std::vector<Tensor> parts;
    std::vector<const Tensor*> pointers;
    if (new_axis) {
      // axis の位置に長さ 1 の軸を足してから繋ぐ = 積み上げ。
      const int64_t rank = seq.sequence[0].rank() + 1;
      const int64_t at = ops::NormalizeAxis(axis, rank, "ConcatFromSequence");
      parts.reserve(seq.sequence.size());
      for (const Tensor& t : seq.sequence) parts.push_back(ops::Unsqueeze(t, {at}));
      for (const Tensor& t : parts) pointers.push_back(&t);
      Set(scope, node, 0, ops::Concat(pointers, at));
    } else {
      for (const Tensor& t : seq.sequence) pointers.push_back(&t);
      Set(scope, node, 0, ops::Concat(pointers, axis));
    }
    return;
  }
  if (op == "SequenceLength") {
    const Value& seq = Value_(scope, node.input[0]);
    Set(scope, node, 0, Tensor::Scalar(static_cast<int64_t>(seq.sequence.size())));
    return;
  }
  if (op == "SequenceAt") {
    const Value& seq = Value_(scope, node.input[0]);
    int64_t index = In(scope, node, 1).AsInt(0);
    if (index < 0) index += static_cast<int64_t>(seq.sequence.size());
    if (index < 0 || index >= static_cast<int64_t>(seq.sequence.size())) {
      Fail("SequenceAt: 添字が範囲外です");
    }
    Set(scope, node, 0, seq.sequence[static_cast<size_t>(index)]);
    return;
  }

  // ---- 制御構造 ----
  if (op == "Loop") {
    RunLoop(node, scope);
    return;
  }
  if (op == "If") {
    RunIf(node, scope);
    return;
  }

  Fail("未対応の演算子です: " + op);
}

void Interpreter::RunLoop(const Node& node, Scope& scope) {
  const Graph& body = node.AttrGraph("body");

  // 入力は [最大回数, 継続条件, 引き継ぐ値...]。前の 2 つは省略できる。
  const size_t carried_count = node.input.size() >= 2 ? node.input.size() - 2 : 0;
  const size_t scan_count = node.output.size() > carried_count ? node.output.size() - carried_count : 0;

  int64_t max_trip = std::numeric_limits<int64_t>::max();
  if (node.HasInput(0)) max_trip = In(scope, node, 0).AsInt(0);
  bool condition = node.HasInput(1) ? In(scope, node, 1).AsInt(0) != 0 : true;

  std::vector<Tensor> carried;
  for (size_t k = 0; k < carried_count; ++k) carried.push_back(In(scope, node, k + 2));

  if (body.inputs.size() < 2 + carried_count) {
    Fail("Loop: 本体グラフの入力数が足りません");
  }

  // 本体の初期値は毎回入れ直さなくてよいので、1 段親のスコープに置く。
  Scope body_consts;
  body_consts.parent = &scope;
  for (const Tensor& init : body.initializers) {
    if (!body_consts.Find(init.name)) body_consts.values[init.name] = Value(init);
  }

  std::vector<std::vector<Tensor>> scans(scan_count);
  for (int64_t iteration = 0; iteration < max_trip && condition; ++iteration) {
    Scope inner;
    inner.parent = &body_consts;
    inner.values[body.inputs[0].name] = Tensor::Scalar(iteration);
    inner.values[body.inputs[1].name] = Tensor::Bool(condition);
    for (size_t k = 0; k < carried_count; ++k) {
      inner.values[body.inputs[k + 2].name] = carried[k];
    }

    RunGraph(body, inner);

    // 出力は [継続条件, 引き継ぐ値..., 走査出力...]。
    const Value* cond_out = inner.Find(body.outputs[0].name);
    if (!cond_out) Fail("Loop: 本体が継続条件を返していません");
    condition = cond_out->tensor.AsInt(0) != 0;

    for (size_t k = 0; k < carried_count; ++k) {
      const Value* v = inner.Find(body.outputs[k + 1].name);
      if (!v) Fail("Loop: 本体が引き継ぐ値を返していません");
      carried[k] = v->tensor;
    }
    for (size_t k = 0; k < scan_count; ++k) {
      const Value* v = inner.Find(body.outputs[1 + carried_count + k].name);
      if (!v) Fail("Loop: 本体が走査出力を返していません");
      scans[k].push_back(v->tensor);
    }
  }

  for (size_t k = 0; k < carried_count; ++k) Set(scope, node, k, std::move(carried[k]));
  for (size_t k = 0; k < scan_count; ++k) {
    // 走査出力は繰り返し回数を軸 0 にして積み上げる。
    std::vector<Tensor> stacked;
    stacked.reserve(scans[k].size());
    for (const Tensor& t : scans[k]) stacked.push_back(ops::Unsqueeze(t, {0}));
    std::vector<const Tensor*> pointers;
    for (const Tensor& t : stacked) pointers.push_back(&t);
    if (pointers.empty()) {
      Set(scope, node, carried_count + k, Tensor());
    } else {
      Set(scope, node, carried_count + k, ops::Concat(pointers, 0));
    }
  }
}

void Interpreter::RunIf(const Node& node, Scope& scope) {
  const bool condition = In(scope, node, 0).AsInt(0) != 0;
  const Graph& branch = node.AttrGraph(condition ? "then_branch" : "else_branch");

  Scope inner;
  inner.parent = &scope;
  RunGraph(branch, inner);

  for (size_t k = 0; k < node.output.size() && k < branch.outputs.size(); ++k) {
    const Value* v = inner.Find(branch.outputs[k].name);
    if (!v) Fail("If: 分岐が出力を返していません");
    Set(scope, node, k, *v);
  }
}

}  // namespace

Session::Session(Model model) : model_(std::move(model)) {}

Session Session::FromFile(const std::string& utf8_path) {
  return Session(LoadModel(utf8_path));
}

Session Session::FromMemory(const uint8_t* data, size_t size) {
  return Session(ParseModel(data, size));
}

std::vector<std::string> Session::InputNames() const {
  std::unordered_set<std::string> initialized;
  for (const Tensor& t : model_.graph.initializers) initialized.insert(t.name);

  std::vector<std::string> names;
  for (const ValueInfo& v : model_.graph.inputs) {
    if (!initialized.count(v.name)) names.push_back(v.name);
  }
  return names;
}

std::vector<std::string> Session::OutputNames() const {
  std::vector<std::string> names;
  for (const ValueInfo& v : model_.graph.outputs) names.push_back(v.name);
  return names;
}

std::vector<Tensor> Session::Run(const std::map<std::string, Tensor>& inputs) const {
  Scope scope;
  for (const auto& [name, tensor] : inputs) scope.values[name] = Value(tensor);

  Interpreter interpreter(model_.opset());
  interpreter.RunGraph(model_.graph, scope);
  if (ProfileEnabled()) PrintProfile(interpreter.costs());

  std::vector<Tensor> outputs;
  for (const ValueInfo& info : model_.graph.outputs) {
    const Value* v = scope.Find(info.name);
    if (!v) throw ExecutionError("出力 '" + info.name + "' が得られませんでした");
    outputs.push_back(v->tensor);
  }
  return outputs;
}

}  // namespace onnx
