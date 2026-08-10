// 計算グラフを頭から順に実行するだけのインタプリタ。
// ONNX のノード列はトポロジカル順であることが仕様で保証されているので、並べ替えはしない。
#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "tensor.h"

namespace onnx {

class Session {
 public:
  explicit Session(Model model);
  // UTF-8 のパスから読む。
  static Session FromFile(const std::string& utf8_path);
  // メモリ上の ONNX から読む (VVM の中身をそのまま渡す用)。
  static Session FromMemory(const uint8_t* data, size_t size);

  const Model& model() const { return model_; }
  const Graph& graph() const { return model_.graph; }

  // グラフの入力名 (initializer で埋まっているものは除く)。
  std::vector<std::string> InputNames() const;
  std::vector<std::string> OutputNames() const;

  // 名前付きの入力を渡して、グラフの出力を宣言順に返す。
  std::vector<Tensor> Run(const std::map<std::string, Tensor>& inputs) const;

 private:
  Model model_;
};

// ノードの実行中に落ちたとき、どのノードだったかを添えて投げ直す。
class ExecutionError : public std::runtime_error {
 public:
  ExecutionError(const std::string& message) : std::runtime_error(message) {}
};

}  // namespace onnx
