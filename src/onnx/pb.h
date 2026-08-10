// protobuf のワイヤ形式を読むだけの最小デコーダ。
// protoc も libprotobuf も使わず、onnx.proto のフィールド番号を直接見て読む。
//
// 必要なワイヤ型は 4 つだけ:
//   0 varint   int32 / int64 / bool / enum
//   1 64bit    double / fixed64
//   2 bytes    string / 埋め込みメッセージ / packed repeated
//   5 32bit    float / fixed32
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace onnx {
namespace pb {

enum WireType { kVarint = 0, kFixed64 = 1, kBytes = 2, kFixed32 = 5 };

class Reader {
 public:
  Reader(const uint8_t* begin, const uint8_t* end) : p_(begin), end_(end) {}

  bool eof() const { return p_ >= end_; }

  // 次のフィールドのタグを読む。データが尽きたら false。
  bool ReadTag(int* field, int* wire_type) {
    if (eof()) return false;
    const uint64_t key = Varint();
    *field = static_cast<int>(key >> 3);
    *wire_type = static_cast<int>(key & 7);
    return true;
  }

  uint64_t Varint() {
    uint64_t result = 0;
    int shift = 0;
    while (p_ < end_) {
      const uint8_t byte = *p_++;
      result |= static_cast<uint64_t>(byte & 0x7f) << shift;
      if ((byte & 0x80) == 0) return result;
      shift += 7;
      if (shift > 63) throw std::runtime_error("protobuf: varint が長すぎます");
    }
    throw std::runtime_error("protobuf: varint の途中で終端しました");
  }

  int64_t Int64() { return static_cast<int64_t>(Varint()); }

  float Float() {
    Need(4);
    uint32_t bits;
    std::memcpy(&bits, p_, 4);
    p_ += 4;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
  }

  double Double() {
    Need(8);
    uint64_t bits;
    std::memcpy(&bits, p_, 8);
    p_ += 8;
    double value;
    std::memcpy(&value, &bits, 8);
    return value;
  }

  std::string String() {
    const uint64_t n = Varint();
    Need(n);
    std::string s(reinterpret_cast<const char*>(p_), static_cast<size_t>(n));
    p_ += n;
    return s;
  }

  // 埋め込みメッセージ (または packed repeated) を範囲として切り出す。
  Reader Sub() {
    const uint64_t n = Varint();
    Need(n);
    Reader sub(p_, p_ + n);
    p_ += n;
    return sub;
  }

  // 読み飛ばす。知らないフィールドはこれで無視する。
  void Skip(int wire_type) {
    switch (wire_type) {
      case kVarint: Varint(); break;
      case kFixed64: Need(8); p_ += 8; break;
      case kBytes: { const uint64_t n = Varint(); Need(n); p_ += n; break; }
      case kFixed32: Need(4); p_ += 4; break;
      default: throw std::runtime_error("protobuf: 未知のワイヤ型 " + std::to_string(wire_type));
    }
  }

  // packed repeated を丸ごと読む。非 packed 版 (1 要素ずつ) にも呼び出し側で対応する。
  void PackedVarints(std::vector<int64_t>* out) {
    while (!eof()) out->push_back(static_cast<int64_t>(Varint()));
  }
  void PackedFloats(std::vector<float>* out) {
    while (!eof()) out->push_back(Float());
  }
  void PackedDoubles(std::vector<float>* out) {
    while (!eof()) out->push_back(static_cast<float>(Double()));
  }

  const uint8_t* data() const { return p_; }
  size_t remaining() const { return static_cast<size_t>(end_ - p_); }

 private:
  void Need(uint64_t n) const {
    if (static_cast<uint64_t>(end_ - p_) < n) {
      throw std::runtime_error("protobuf: データが足りません");
    }
  }

  const uint8_t* p_;
  const uint8_t* end_;
};

}  // namespace pb
}  // namespace onnx
