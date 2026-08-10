#include "json.h"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace json {
namespace {

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("json: " + message); }

class Parser {
 public:
  explicit Parser(const std::string& text) : text_(text) {}

  Value ParseValue() {
    SkipSpace();
    if (pos_ >= text_.size()) Fail("値がありません");
    switch (text_[pos_]) {
      case '{': return ParseObject();
      case '[': return ParseArray();
      case '"': {
        Value v;
        v.type = Value::Type::kString;
        v.string = ParseString();
        return v;
      }
      case 't': Expect("true"); return MakeBool(true);
      case 'f': Expect("false"); return MakeBool(false);
      case 'n': Expect("null"); return Value();
      default: return ParseNumber();
    }
  }

  void SkipSpace() {
    while (pos_ < text_.size() &&
           (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' || text_[pos_] == '\r')) {
      ++pos_;
    }
  }

  size_t pos() const { return pos_; }
  size_t size() const { return text_.size(); }

 private:
  static Value MakeBool(bool b) {
    Value v;
    v.type = Value::Type::kBool;
    v.boolean = b;
    return v;
  }

  void Expect(const char* literal) {
    const size_t n = std::char_traits<char>::length(literal);
    if (text_.compare(pos_, n, literal) != 0) Fail("予期しないトークンです");
    pos_ += n;
  }

  char Take() {
    if (pos_ >= text_.size()) Fail("途中で終わりました");
    return text_[pos_++];
  }

  std::string ParseString() {
    if (Take() != '"') Fail("文字列の開始が '\"' ではありません");
    std::string out;
    for (;;) {
      const char c = Take();
      if (c == '"') return out;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      const char escape = Take();
      switch (escape) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          // \uXXXX を UTF-8 にする。サロゲートペアもまとめる。
          uint32_t code = ParseHex4();
          if (code >= 0xD800 && code <= 0xDBFF && text_.compare(pos_, 2, "\\u") == 0) {
            pos_ += 2;
            const uint32_t low = ParseHex4();
            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
          }
          AppendUtf8(code, &out);
          break;
        }
        default: Fail("未知のエスケープです");
      }
    }
  }

  uint32_t ParseHex4() {
    uint32_t value = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = Take();
      value <<= 4;
      if (c >= '0' && c <= '9') value |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') value |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') value |= static_cast<uint32_t>(c - 'A' + 10);
      else Fail("16 進数ではありません");
    }
    return value;
  }

  static void AppendUtf8(uint32_t code, std::string* out) {
    if (code < 0x80) {
      out->push_back(static_cast<char>(code));
    } else if (code < 0x800) {
      out->push_back(static_cast<char>(0xC0 | (code >> 6)));
      out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else if (code < 0x10000) {
      out->push_back(static_cast<char>(0xE0 | (code >> 12)));
      out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
      out->push_back(static_cast<char>(0xF0 | (code >> 18)));
      out->push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
  }

  Value ParseNumber() {
    const size_t start = pos_;
    if (pos_ < text_.size() && (text_[pos_] == '-' || text_[pos_] == '+')) ++pos_;
    while (pos_ < text_.size() && (std::isdigit(static_cast<unsigned char>(text_[pos_])) ||
                                   text_[pos_] == '.' || text_[pos_] == 'e' || text_[pos_] == 'E' ||
                                   text_[pos_] == '-' || text_[pos_] == '+')) {
      ++pos_;
    }
    if (start == pos_) Fail("数値ではありません");

    Value v;
    v.type = Value::Type::kNumber;
    v.number = std::strtod(text_.substr(start, pos_ - start).c_str(), nullptr);
    return v;
  }

  Value ParseArray() {
    Value v;
    v.type = Value::Type::kArray;
    ++pos_;  // '['
    SkipSpace();
    if (pos_ < text_.size() && text_[pos_] == ']') {
      ++pos_;
      return v;
    }
    for (;;) {
      v.array.push_back(ParseValue());
      SkipSpace();
      const char c = Take();
      if (c == ']') return v;
      if (c != ',') Fail("配列の区切りが ',' ではありません");
    }
  }

  Value ParseObject() {
    Value v;
    v.type = Value::Type::kObject;
    ++pos_;  // '{'
    SkipSpace();
    if (pos_ < text_.size() && text_[pos_] == '}') {
      ++pos_;
      return v;
    }
    for (;;) {
      SkipSpace();
      std::string key = ParseString();
      SkipSpace();
      if (Take() != ':') Fail("キーの後が ':' ではありません");
      v.object.emplace_back(std::move(key), ParseValue());
      SkipSpace();
      const char c = Take();
      if (c == '}') return v;
      if (c != ',') Fail("オブジェクトの区切りが ',' ではありません");
    }
  }

  const std::string& text_;
  size_t pos_ = 0;
};

}  // namespace

bool Value::Has(const std::string& key) const { return Get(key) != nullptr; }

const Value* Value::Get(const std::string& key) const {
  for (const auto& [name, value] : object) {
    if (name == key) return &value;
  }
  return nullptr;
}

const Value& Value::At(const std::string& key) const {
  const Value* v = Get(key);
  if (!v) throw std::runtime_error("json: キー '" + key + "' がありません");
  return *v;
}

const Value& Value::At(size_t index) const {
  if (!IsArray() || index >= array.size()) throw std::runtime_error("json: 添字が範囲外です");
  return array[index];
}

std::string Value::AsString() const {
  if (type != Type::kString) throw std::runtime_error("json: 文字列ではありません");
  return string;
}

double Value::AsNumber() const {
  if (type != Type::kNumber) throw std::runtime_error("json: 数値ではありません");
  return number;
}

int64_t Value::AsInt() const { return static_cast<int64_t>(std::llround(AsNumber())); }

bool Value::AsBool() const {
  if (type != Type::kBool) throw std::runtime_error("json: 真偽値ではありません");
  return boolean;
}

Value Parse(const std::string& text) {
  Parser parser(text);
  Value value = parser.ParseValue();
  parser.SkipSpace();
  if (parser.pos() != parser.size()) throw std::runtime_error("json: 末尾に余分な文字があります");
  return value;
}

namespace {

void DumpInto(const Value& value, Writer* w) {
  switch (value.type) {
    case Value::Type::kNull: w->Null(); break;
    case Value::Type::kBool: w->Bool(value.boolean); break;
    case Value::Type::kNumber: w->Number(value.number); break;
    case Value::Type::kString: w->String(value.string); break;
    case Value::Type::kArray:
      w->BeginArray();
      for (const Value& item : value.array) DumpInto(item, w);
      w->EndArray();
      break;
    case Value::Type::kObject:
      w->BeginObject();
      for (const auto& [key, item] : value.object) {
        w->Key(key);
        DumpInto(item, w);
      }
      w->EndObject();
      break;
  }
}

}  // namespace

std::string Dump(const Value& value) {
  Writer w;
  DumpInto(value, &w);
  return w.str();
}

void Writer::Separate() {
  if (after_key_) {
    after_key_ = false;
    return;
  }
  if (need_comma_) out_ += ',';
  need_comma_ = true;
}

Writer& Writer::BeginObject() {
  Separate();
  out_ += '{';
  need_comma_ = false;
  return *this;
}
Writer& Writer::EndObject() {
  out_ += '}';
  need_comma_ = true;
  return *this;
}
Writer& Writer::BeginArray() {
  Separate();
  out_ += '[';
  need_comma_ = false;
  return *this;
}
Writer& Writer::EndArray() {
  out_ += ']';
  need_comma_ = true;
  return *this;
}
Writer& Writer::Key(const std::string& key) {
  Separate();
  out_ += Quote(key);
  out_ += ':';
  after_key_ = true;
  return *this;
}
Writer& Writer::String(const std::string& value) {
  Separate();
  out_ += Quote(value);
  return *this;
}
Writer& Writer::Number(double value) {
  Separate();
  // 往復できる最短表記で書く。
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  out_.append(buffer, result.ptr);
  return *this;
}
Writer& Writer::Float(float value) {
  Separate();
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  out_.append(buffer, result.ptr);
  return *this;
}
Writer& Writer::Int(int64_t value) {
  Separate();
  out_ += std::to_string(value);
  return *this;
}
Writer& Writer::Bool(bool value) {
  Separate();
  out_ += value ? "true" : "false";
  return *this;
}
Writer& Writer::Null() {
  Separate();
  out_ += "null";
  return *this;
}
Writer& Writer::Raw(const std::string& json) {
  Separate();
  out_ += json;
  return *this;
}

std::string Quote(const std::string& text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(c); break;
    }
  }
  return out + "\"";
}

}  // namespace json
