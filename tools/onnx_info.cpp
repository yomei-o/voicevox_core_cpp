// ONNX の中身を見る道具。入出力の名前と型、使われている演算子の一覧を出す。
//
//   onnx_info model\d.onnx
//   onnx_info model\pi.onnx --nodes    (ノードも全部出す)
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "onnx/runtime.h"

namespace {

std::string TypeAndShape(const onnx::ValueInfo& info) {
  std::string out = onnx::DTypeName(info.dtype);
  out += "[";
  for (size_t k = 0; k < info.dims.size(); ++k) {
    if (k) out += ", ";
    if (!info.dim_params[k].empty()) out += info.dim_params[k];
    else if (info.dims[k] < 0) out += "?";
    else out += std::to_string(info.dims[k]);
  }
  return out + "]";
}

void PrintValues(const char* label, const std::vector<onnx::ValueInfo>& values) {
  std::printf("%s (%zu)\n", label, values.size());
  for (const onnx::ValueInfo& v : values) {
    std::printf("    %-28s %s\n", v.name.c_str(), TypeAndShape(v).c_str());
  }
}

// サブグラフも含めて演算子を数える。
void CountOps(const onnx::Graph& graph, std::map<std::string, int>* counts) {
  for (const onnx::Node& node : graph.nodes) {
    (*counts)[node.op_type]++;
    for (const onnx::Attribute& attr : node.attribute) {
      if (attr.g) CountOps(*attr.g, counts);
    }
  }
}

void PrintNodes(const onnx::Graph& graph, const std::string& indent) {
  for (size_t k = 0; k < graph.nodes.size(); ++k) {
    const onnx::Node& node = graph.nodes[k];
    std::printf("%s[%zu] %s %s\n", indent.c_str(), k, node.op_type.c_str(), node.name.c_str());
    for (const std::string& in : node.input) {
      std::printf("%s      in : %s\n", indent.c_str(), in.empty() ? "(なし)" : in.c_str());
    }
    for (const std::string& out : node.output) {
      std::printf("%s      out: %s\n", indent.c_str(), out.c_str());
    }
    for (const onnx::Attribute& attr : node.attribute) {
      if (!attr.g) continue;
      std::printf("%s      本体グラフ:\n", indent.c_str());
      PrintNodes(*attr.g, indent + "        ");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  std::system("chcp 65001 > nul");
#endif
  if (argc < 2) {
    std::fprintf(stderr, "使い方: onnx_info <model.onnx> [--nodes]\n");
    return 1;
  }
  const bool show_nodes = (argc > 2 && std::string(argv[2]) == "--nodes");

  try {
    const onnx::Model model = onnx::LoadModel(argv[1]);
    const onnx::Graph& graph = model.graph;

    std::printf("graph \"%s\"\n", graph.name.c_str());
    std::printf("  ir_version : %lld\n", static_cast<long long>(model.ir_version));
    std::printf("  producer   : %s\n", model.producer.c_str());
    std::printf("  opset      : ");
    for (const auto& [domain, version] : model.opsets) {
      std::printf("%s=%lld ", domain.empty() ? "ai.onnx" : domain.c_str(),
                  static_cast<long long>(version));
    }
    std::printf("\n  ");

    PrintValues("inputs", graph.inputs);
    std::printf("  ");
    PrintValues("outputs", graph.outputs);

    size_t weights = 0;
    for (const onnx::Tensor& t : graph.initializers) weights += t.size();
    std::printf("  initializers (%zu) 合計 %.2f M 要素\n", graph.initializers.size(),
                static_cast<double>(weights) / 1e6);

    std::map<std::string, int> counts;
    CountOps(graph, &counts);
    std::printf("  nodes (%zu)\n", graph.nodes.size());
    for (const auto& [op, count] : counts) std::printf("    %-22s %d\n", op.c_str(), count);

    if (show_nodes) {
      std::printf("\n");
      PrintNodes(graph, "  ");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[エラー] %s\n", e.what());
    return 1;
  }
  return 0;
}
