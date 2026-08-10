#include "model.h"

#include <filesystem>
#include <fstream>

#include "pb.h"

namespace onnx {
namespace {

// ---- onnx.proto のフィールド番号 --------------------------------------------
// 名前は onnx.proto のフィールド名に合わせてある。
namespace field {
// TensorProto
constexpr int kTensorDims = 1, kTensorDataType = 2, kTensorFloatData = 4, kTensorInt32Data = 5,
              kTensorInt64Data = 7, kTensorName = 8, kTensorRawData = 9, kTensorDoubleData = 10,
              kTensorUint64Data = 11, kTensorDataLocation = 14;
// AttributeProto
constexpr int kAttrName = 1, kAttrF = 2, kAttrI = 3, kAttrS = 4, kAttrT = 5, kAttrG = 6,
              kAttrFloats = 7, kAttrInts = 8, kAttrStrings = 9, kAttrType = 20;
// NodeProto
constexpr int kNodeInput = 1, kNodeOutput = 2, kNodeName = 3, kNodeOpType = 4, kNodeAttribute = 5,
              kNodeDomain = 7;
// ValueInfoProto
constexpr int kValueName = 1, kValueType = 2;
// TypeProto
constexpr int kTypeTensor = 1, kTypeSequence = 4;
// TypeProto.Tensor
constexpr int kTensorTypeElemType = 1, kTensorTypeShape = 2;
// TensorShapeProto / Dimension
constexpr int kShapeDim = 1, kDimValue = 1, kDimParam = 2;
// GraphProto
constexpr int kGraphNode = 1, kGraphName = 2, kGraphInitializer = 5, kGraphInput = 11,
              kGraphOutput = 12;
// ModelProto
constexpr int kModelIrVersion = 1, kModelProducer = 2, kModelGraph = 7, kModelOpsetImport = 8;
// OperatorSetIdProto
constexpr int kOpsetDomain = 1, kOpsetVersion = 2;
}  // namespace field

DType ToDType(int64_t data_type) {
  switch (data_type) {
    case 1: return DType::kFloat;
    case 3: return DType::kInt8;
    case 6: return DType::kInt32;
    case 7: return DType::kInt64;
    case 9: return DType::kBool;
    case 11: return DType::kDouble;
    case 0: return DType::kUndefined;
    default:
      throw std::runtime_error("ONNX: 未対応のデータ型 " + std::to_string(data_type));
  }
}

// raw_data (リトルエンディアンの生バイト列) を型に応じて展開する。
void UnpackRaw(const std::string& raw, DType dtype, Tensor* out) {
  const auto* bytes = reinterpret_cast<const uint8_t*>(raw.data());
  const size_t n = raw.size();
  switch (dtype) {
    case DType::kFloat: {
      out->f.resize(n / 4);
      std::memcpy(out->f.data(), bytes, out->f.size() * 4);
      break;
    }
    case DType::kDouble: {
      out->f.resize(n / 8);
      for (size_t k = 0; k < out->f.size(); ++k) {
        double v;
        std::memcpy(&v, bytes + k * 8, 8);
        out->f[k] = static_cast<float>(v);
      }
      break;
    }
    case DType::kInt64: {
      out->i.resize(n / 8);
      std::memcpy(out->i.data(), bytes, out->i.size() * 8);
      break;
    }
    case DType::kInt32: {
      out->i.resize(n / 4);
      for (size_t k = 0; k < out->i.size(); ++k) {
        int32_t v;
        std::memcpy(&v, bytes + k * 4, 4);
        out->i[k] = v;
      }
      break;
    }
    case DType::kBool:
    case DType::kInt8: {
      out->i.resize(n);
      for (size_t k = 0; k < n; ++k) out->i[k] = static_cast<int8_t>(bytes[k]);
      break;
    }
    default:
      throw std::runtime_error("ONNX: raw_data を展開できない型です");
  }
}

Tensor ParseTensor(pb::Reader r) {
  Tensor t;
  int64_t data_type = 0;
  std::string raw;
  bool has_raw = false;
  std::vector<int64_t> int_data;   // int32_data / int64_data / uint64_data
  std::vector<float> float_data;   // float_data / double_data

  int f, wt;
  while (r.ReadTag(&f, &wt)) {
    switch (f) {
      case field::kTensorDims:
        if (wt == pb::kBytes) {
          pb::Reader sub = r.Sub();
          sub.PackedVarints(&t.shape);
        } else {
          t.shape.push_back(r.Int64());
        }
        break;
      case field::kTensorDataType: data_type = r.Int64(); break;
      case field::kTensorName: t.name = r.String(); break;
      case field::kTensorRawData: raw = r.String(); has_raw = true; break;
      case field::kTensorFloatData:
        if (wt == pb::kBytes) { pb::Reader sub = r.Sub(); sub.PackedFloats(&float_data); }
        else float_data.push_back(r.Float());
        break;
      case field::kTensorDoubleData:
        if (wt == pb::kBytes) { pb::Reader sub = r.Sub(); sub.PackedDoubles(&float_data); }
        else float_data.push_back(static_cast<float>(r.Double()));
        break;
      case field::kTensorInt32Data:
      case field::kTensorInt64Data:
      case field::kTensorUint64Data:
        if (wt == pb::kBytes) { pb::Reader sub = r.Sub(); sub.PackedVarints(&int_data); }
        else int_data.push_back(r.Int64());
        break;
      case field::kTensorDataLocation:
        if (r.Int64() != 0) {
          throw std::runtime_error("ONNX: 外部データ参照 (external_data) には未対応です");
        }
        break;
      default: r.Skip(wt); break;
    }
  }

  t.dtype = ToDType(data_type);
  if (has_raw) {
    UnpackRaw(raw, t.dtype, &t);
  } else if (t.IsInt()) {
    // int32_data には bool も詰められる。
    t.i = std::move(int_data);
  } else {
    t.f = std::move(float_data);
  }

  // 宣言された要素数と実体が食い違っていたら、そこで気付けるようにする。
  const size_t have = t.IsInt() ? t.i.size() : t.f.size();
  if (have != t.size()) {
    throw std::runtime_error("ONNX: initializer '" + t.name + "' の要素数が shape と合いません");
  }
  return t;
}

std::shared_ptr<Graph> ParseGraph(pb::Reader r);

Attribute ParseAttribute(pb::Reader r) {
  Attribute a;
  int f, wt;
  while (r.ReadTag(&f, &wt)) {
    switch (f) {
      case field::kAttrName: a.name = r.String(); break;
      case field::kAttrType: a.type = static_cast<AttrType>(r.Int64()); break;
      case field::kAttrF: a.f = r.Float(); break;
      case field::kAttrI: a.i = r.Int64(); break;
      case field::kAttrS: a.s = r.String(); break;
      case field::kAttrT: a.t = ParseTensor(r.Sub()); break;
      case field::kAttrG: a.g = ParseGraph(r.Sub()); break;
      case field::kAttrFloats:
        if (wt == pb::kBytes) { pb::Reader sub = r.Sub(); sub.PackedFloats(&a.floats); }
        else a.floats.push_back(r.Float());
        break;
      case field::kAttrInts:
        if (wt == pb::kBytes) { pb::Reader sub = r.Sub(); sub.PackedVarints(&a.ints); }
        else a.ints.push_back(r.Int64());
        break;
      case field::kAttrStrings: a.strings.push_back(r.String()); break;
      default: r.Skip(wt); break;
    }
  }
  return a;
}

Node ParseNode(pb::Reader r) {
  Node n;
  int f, wt;
  while (r.ReadTag(&f, &wt)) {
    switch (f) {
      case field::kNodeInput: n.input.push_back(r.String()); break;
      case field::kNodeOutput: n.output.push_back(r.String()); break;
      case field::kNodeName: n.name = r.String(); break;
      case field::kNodeOpType: n.op_type = r.String(); break;
      case field::kNodeDomain: n.domain = r.String(); break;
      case field::kNodeAttribute: n.attribute.push_back(ParseAttribute(r.Sub())); break;
      default: r.Skip(wt); break;
    }
  }
  return n;
}

// TypeProto.Tensor の shape を読む。dim_value が無い軸は -1 (動的) にする。
void ParseTensorType(pb::Reader r, ValueInfo* v) {
  int f, wt;
  while (r.ReadTag(&f, &wt)) {
    switch (f) {
      case field::kTensorTypeElemType: v->dtype = ToDType(r.Int64()); break;
      case field::kTensorTypeShape: {
        pb::Reader shape = r.Sub();
        int sf, swt;
        while (shape.ReadTag(&sf, &swt)) {
          if (sf != field::kShapeDim) { shape.Skip(swt); continue; }
          pb::Reader dim = shape.Sub();
          int64_t value = -1;
          std::string param;
          int df, dwt;
          while (dim.ReadTag(&df, &dwt)) {
            if (df == field::kDimValue) value = dim.Int64();
            else if (df == field::kDimParam) param = dim.String();
            else dim.Skip(dwt);
          }
          v->dims.push_back(value);
          v->dim_params.push_back(param);
        }
        break;
      }
      default: r.Skip(wt); break;
    }
  }
}

ValueInfo ParseValueInfo(pb::Reader r) {
  ValueInfo v;
  int f, wt;
  while (r.ReadTag(&f, &wt)) {
    switch (f) {
      case field::kValueName: v.name = r.String(); break;
      case field::kValueType: {
        pb::Reader type = r.Sub();
        int tf, twt;
        while (type.ReadTag(&tf, &twt)) {
          if (tf == field::kTypeTensor) {
            ParseTensorType(type.Sub(), &v);
          } else if (tf == field::kTypeSequence) {
            v.is_sequence = true;
            type.Skip(twt);
          } else {
            type.Skip(twt);
          }
        }
        break;
      }
      default: r.Skip(wt); break;
    }
  }
  return v;
}

std::shared_ptr<Graph> ParseGraph(pb::Reader r) {
  auto g = std::make_shared<Graph>();
  int f, wt;
  while (r.ReadTag(&f, &wt)) {
    switch (f) {
      case field::kGraphNode: g->nodes.push_back(ParseNode(r.Sub())); break;
      case field::kGraphName: g->name = r.String(); break;
      case field::kGraphInitializer: g->initializers.push_back(ParseTensor(r.Sub())); break;
      case field::kGraphInput: g->inputs.push_back(ParseValueInfo(r.Sub())); break;
      case field::kGraphOutput: g->outputs.push_back(ParseValueInfo(r.Sub())); break;
      default: r.Skip(wt); break;
    }
  }
  return g;
}

}  // namespace

const Attribute* Node::Attr(const std::string& key) const {
  for (const Attribute& a : attribute) {
    if (a.name == key) return &a;
  }
  return nullptr;
}

int64_t Node::AttrInt(const std::string& key, int64_t fallback) const {
  const Attribute* a = Attr(key);
  if (!a) return fallback;
  if (!a->ints.empty()) return a->ints[0];
  return a->i;
}

float Node::AttrFloat(const std::string& key, float fallback) const {
  const Attribute* a = Attr(key);
  if (!a) return fallback;
  if (!a->floats.empty()) return a->floats[0];
  return a->f;
}

std::string Node::AttrString(const std::string& key, const std::string& fallback) const {
  const Attribute* a = Attr(key);
  return a ? a->s : fallback;
}

std::vector<int64_t> Node::AttrInts(const std::string& key,
                                    const std::vector<int64_t>& fallback) const {
  const Attribute* a = Attr(key);
  return a ? a->ints : fallback;
}

const Graph& Node::AttrGraph(const std::string& key) const {
  const Attribute* a = Attr(key);
  if (!a || !a->g) {
    throw std::runtime_error(op_type + ": 属性 '" + key + "' (グラフ) がありません");
  }
  return *a->g;
}

Model ParseModel(const uint8_t* data, size_t size) {
  Model model;
  pb::Reader r(data, data + size);
  int f, wt;
  while (r.ReadTag(&f, &wt)) {
    switch (f) {
      case field::kModelIrVersion: model.ir_version = r.Int64(); break;
      case field::kModelProducer: model.producer = r.String(); break;
      case field::kModelGraph: model.graph = std::move(*ParseGraph(r.Sub())); break;
      case field::kModelOpsetImport: {
        pb::Reader op = r.Sub();
        std::string domain;
        int64_t version = 0;
        int of, owt;
        while (op.ReadTag(&of, &owt)) {
          if (of == field::kOpsetDomain) domain = op.String();
          else if (of == field::kOpsetVersion) version = op.Int64();
          else op.Skip(owt);
        }
        // "ai.onnx" は既定ドメインの別名。
        if (domain == "ai.onnx") domain.clear();
        model.opsets[domain] = version;
        break;
      }
      default: r.Skip(wt); break;
    }
  }
  if (model.graph.nodes.empty()) {
    throw std::runtime_error("ONNX: グラフが空です (ファイルが壊れている可能性があります)");
  }
  return model;
}

Model LoadModel(const std::string& utf8_path) {
  const std::filesystem::path path = std::filesystem::u8path(utf8_path);
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("ONNX を開けません: " + utf8_path);

  in.seekg(0, std::ios::end);
  const auto size = static_cast<size_t>(in.tellg());
  in.seekg(0, std::ios::beg);

  std::vector<uint8_t> bytes(size);
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
  if (!in) throw std::runtime_error("ONNX を読めません: " + utf8_path);

  return ParseModel(bytes.data(), bytes.size());
}

const char* DTypeName(DType dtype) {
  switch (dtype) {
    case DType::kFloat: return "float32";
    case DType::kDouble: return "float64";
    case DType::kInt8: return "int8";
    case DType::kInt32: return "int32";
    case DType::kInt64: return "int64";
    case DType::kBool: return "bool";
    default: return "undefined";
  }
}

std::string ShapeString(const std::vector<int64_t>& shape) {
  std::string s = "[";
  for (size_t k = 0; k < shape.size(); ++k) {
    if (k) s += ", ";
    s += std::to_string(shape[k]);
  }
  return s + "]";
}

}  // namespace onnx
