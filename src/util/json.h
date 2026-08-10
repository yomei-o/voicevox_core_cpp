// manifest.json / metas.json を読むだけの小さな JSON パーサ。
// 外部ライブラリを使わないための最小実装で、読み取り専用。
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace json {

class Value {
 public:
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

  Type type = Type::kNull;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<Value> array;
  std::vector<std::pair<std::string, Value>> object;

  bool IsNull() const { return type == Type::kNull; }
  bool IsObject() const { return type == Type::kObject; }
  bool IsArray() const { return type == Type::kArray; }

  bool Has(const std::string& key) const;
  // 無ければ例外。
  const Value& At(const std::string& key) const;
  const Value& At(size_t index) const;
  // 無ければ既定値。
  const Value* Get(const std::string& key) const;

  std::string AsString() const;
  double AsNumber() const;
  int64_t AsInt() const;
  bool AsBool() const;

  size_t size() const { return IsArray() ? array.size() : object.size(); }
};

// 失敗したら std::runtime_error。
Value Parse(const std::string& text);

// 文字列を JSON のリテラルとして書き出す。
std::string Quote(const std::string& text);

// 読み込んだ値を JSON に書き戻す (詰めた形)。
std::string Dump(const Value& value);

// 詰めて書く JSON ライタ。カンマは自分で入れる。
class Writer {
 public:
  Writer& BeginObject();
  Writer& EndObject();
  Writer& BeginArray();
  Writer& EndArray();
  Writer& Key(const std::string& key);
  Writer& String(const std::string& value);
  Writer& Number(double value);
  Writer& Float(float value);
  Writer& Int(int64_t value);
  Writer& Bool(bool value);
  Writer& Null();
  // 出来合いの JSON をそのまま差し込む。
  Writer& Raw(const std::string& json);

  const std::string& str() const { return out_; }

 private:
  void Separate();

  std::string out_;
  bool need_comma_ = false;
  bool after_key_ = false;
};

}  // namespace json
