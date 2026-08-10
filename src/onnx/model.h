// ONNX ファイルをそのまま写した計算グラフ。onnx.proto の構造をほぼ 1:1 で持つ。
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tensor.h"

namespace onnx {

struct Graph;

// AttributeProto.AttributeType
enum class AttrType : int32_t {
  kUndefined = 0,
  kFloat = 1,
  kInt = 2,
  kString = 3,
  kTensor = 4,
  kGraph = 5,
  kFloats = 6,
  kInts = 7,
  kStrings = 8,
  kTensors = 9,
  kGraphs = 10,
};

struct Attribute {
  std::string name;
  AttrType type = AttrType::kUndefined;
  float f = 0.f;
  int64_t i = 0;
  std::string s;
  std::vector<float> floats;
  std::vector<int64_t> ints;
  std::vector<std::string> strings;
  Tensor t;
  std::shared_ptr<Graph> g;  // Loop / If の本体
};

struct Node {
  std::string name;
  std::string op_type;
  std::string domain;
  std::vector<std::string> input;
  std::vector<std::string> output;
  std::vector<Attribute> attribute;

  const Attribute* Attr(const std::string& key) const;
  int64_t AttrInt(const std::string& key, int64_t fallback) const;
  float AttrFloat(const std::string& key, float fallback) const;
  std::string AttrString(const std::string& key, const std::string& fallback) const;
  std::vector<int64_t> AttrInts(const std::string& key,
                                const std::vector<int64_t>& fallback = {}) const;
  const Graph& AttrGraph(const std::string& key) const;

  // 省略された入力は空文字列で来る。
  bool HasInput(size_t index) const {
    return index < input.size() && !input[index].empty();
  }
};

// グラフの入出力の宣言。次元は動的なことが多いので、値が決まらない軸は -1。
struct ValueInfo {
  std::string name;
  DType dtype = DType::kUndefined;
  std::vector<int64_t> dims;
  std::vector<std::string> dim_params;  // "length" のような記号次元の名前
  bool is_sequence = false;
};

struct Graph {
  std::string name;
  std::vector<Node> nodes;
  std::vector<Tensor> initializers;
  std::vector<ValueInfo> inputs;
  std::vector<ValueInfo> outputs;
};

struct Model {
  int64_t ir_version = 0;
  std::string producer;
  std::map<std::string, int64_t> opsets;  // domain -> version ("" が ai.onnx)
  Graph graph;

  // ai.onnx のバージョン。Squeeze/Softmax など、版で意味が変わる op の判定に使う。
  int64_t opset() const {
    const auto it = opsets.find("");
    return it == opsets.end() ? 0 : it->second;
  }
};

// メモリ上の ONNX (ModelProto) を読む。
Model ParseModel(const uint8_t* data, size_t size);
// UTF-8 のパスから読む。
Model LoadModel(const std::string& utf8_path);

}  // namespace onnx
