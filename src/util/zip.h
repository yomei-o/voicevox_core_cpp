// zip の読み書き。VVM は zip なので必要になるが、外部ライブラリは使わない。
// 読みは deflate (method 8) と無圧縮 (method 0) の両方に対応する。
// 書きは無圧縮のみ。ONNX の重みはほとんど縮まないので、これで困らない。
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace zip {

struct Entry {
  std::string name;
  uint16_t method = 0;
  uint32_t crc32 = 0;
  uint64_t compressed_size = 0;
  uint64_t uncompressed_size = 0;
  uint64_t local_header_offset = 0;
};

class Archive {
 public:
  explicit Archive(const std::string& utf8_path);
  explicit Archive(std::vector<uint8_t> bytes);

  bool Has(const std::string& name) const;
  // 展開したバイト列を返す。無ければ例外。
  std::vector<uint8_t> Read(const std::string& name) const;
  const std::vector<Entry>& entries() const { return entries_; }

 private:
  void ParseCentralDirectory();

  std::vector<uint8_t> bytes_;
  std::vector<Entry> entries_;
};

// 無圧縮の zip を書く。members は [アーカイブ内の名前, 中身]。
void Write(const std::string& utf8_path,
           const std::vector<std::pair<std::string, std::vector<uint8_t>>>& members);

// deflate ストリームを展開する (RFC 1951)。
std::vector<uint8_t> Inflate(const uint8_t* data, size_t size, size_t expected_size);

uint32_t Crc32(const uint8_t* data, size_t size);

}  // namespace zip
