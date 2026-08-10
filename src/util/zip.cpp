#include "zip.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace zip {
namespace {

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("zip: " + message); }

uint16_t ReadU16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t ReadU32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void PutU16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xff));
  out.push_back(static_cast<uint8_t>(v >> 8));
}
void PutU32(std::vector<uint8_t>& out, uint32_t v) {
  for (int k = 0; k < 4; ++k) out.push_back(static_cast<uint8_t>((v >> (8 * k)) & 0xff));
}

// ---- inflate (RFC 1951) -----------------------------------------------------
// 構成は zlib の puff.c と同じ「正準ハフマン符号を符号長のヒストグラムで引く」方式。

struct BitReader {
  const uint8_t* data;
  size_t size;
  size_t pos = 0;
  uint32_t buffer = 0;
  int count = 0;

  int Bits(int need) {
    while (count < need) {
      if (pos >= size) Fail("deflate: データが途中で終わりました");
      buffer |= static_cast<uint32_t>(data[pos++]) << count;
      count += 8;
    }
    const int value = static_cast<int>(buffer & ((1u << need) - 1));
    buffer >>= need;
    count -= need;
    return value;
  }
  void AlignToByte() {
    buffer = 0;
    count = 0;
  }
};

struct Huffman {
  // count[len] = その符号長を持つ符号の数、symbol は符号長順に並べたシンボル。
  uint16_t count[16] = {};
  std::vector<uint16_t> symbol;

  void Build(const uint8_t* lengths, int n) {
    std::memset(count, 0, sizeof(count));
    for (int k = 0; k < n; ++k) ++count[lengths[k]];
    if (count[0] == n) Fail("deflate: 符号が空です");

    int left = 1;
    for (int len = 1; len <= 15; ++len) {
      left <<= 1;
      left -= count[len];
      if (left < 0) Fail("deflate: 符号長が不正です");
    }
    uint16_t offsets[16] = {};
    for (int len = 1; len < 15; ++len) offsets[len + 1] = offsets[len] + count[len];

    symbol.assign(static_cast<size_t>(n), 0);
    for (int k = 0; k < n; ++k) {
      if (lengths[k]) symbol[offsets[lengths[k]]++] = static_cast<uint16_t>(k);
    }
  }

  int Decode(BitReader& br) const {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; ++len) {
      code |= br.Bits(1);
      const int n = count[len];
      if (code - n < first) return symbol[static_cast<size_t>(index + (code - first))];
      index += n;
      first = (first + n) << 1;
      code <<= 1;
    }
    Fail("deflate: 符号を解読できません");
  }
};

const uint16_t kLengthBase[29] = {3,  4,  5,  6,  7,  8,  9,  10,  11,  13,  15,  17,  19,  23, 27,
                                  31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const uint16_t kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                   2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const uint16_t kDistBase[30] = {1,    2,    3,    4,    5,    7,     9,     13,    17,   25,
                                33,   49,   65,   97,   129,  193,   257,   385,   513,  769,
                                1025, 1537, 2049, 3073, 4097, 6145,  8193,  12289, 16385, 24577};
const uint16_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2,  2,  3,  3,  4,  4,  5,  5,  6,
                                 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

void InflateBlock(BitReader& br, const Huffman& lencode, const Huffman& distcode,
                  std::vector<uint8_t>& out) {
  for (;;) {
    const int symbol = lencode.Decode(br);
    if (symbol < 256) {
      out.push_back(static_cast<uint8_t>(symbol));
      continue;
    }
    if (symbol == 256) return;

    const int len_index = symbol - 257;
    if (len_index >= 29) Fail("deflate: 長さ符号が不正です");
    const int length = kLengthBase[len_index] + br.Bits(kLengthExtra[len_index]);

    const int dist_symbol = distcode.Decode(br);
    if (dist_symbol >= 30) Fail("deflate: 距離符号が不正です");
    const int distance = kDistBase[dist_symbol] + br.Bits(kDistExtra[dist_symbol]);
    if (static_cast<size_t>(distance) > out.size()) Fail("deflate: 参照先が範囲外です");

    const size_t from = out.size() - static_cast<size_t>(distance);
    for (int k = 0; k < length; ++k) out.push_back(out[from + static_cast<size_t>(k)]);
  }
}

void BuildFixedCodes(Huffman* lencode, Huffman* distcode) {
  uint8_t lengths[288];
  for (int k = 0; k < 144; ++k) lengths[k] = 8;
  for (int k = 144; k < 256; ++k) lengths[k] = 9;
  for (int k = 256; k < 280; ++k) lengths[k] = 7;
  for (int k = 280; k < 288; ++k) lengths[k] = 8;
  lencode->Build(lengths, 288);

  uint8_t dist_lengths[30];
  for (int k = 0; k < 30; ++k) dist_lengths[k] = 5;
  distcode->Build(dist_lengths, 30);
}

void BuildDynamicCodes(BitReader& br, Huffman* lencode, Huffman* distcode) {
  static const uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

  const int nlen = br.Bits(5) + 257;
  const int ndist = br.Bits(5) + 1;
  const int ncode = br.Bits(4) + 4;
  if (nlen > 286 || ndist > 30) Fail("deflate: 符号表が大きすぎます");

  uint8_t code_lengths[19] = {};
  for (int k = 0; k < ncode; ++k) code_lengths[kOrder[k]] = static_cast<uint8_t>(br.Bits(3));

  Huffman code_huffman;
  code_huffman.Build(code_lengths, 19);

  uint8_t lengths[286 + 30] = {};
  int index = 0;
  while (index < nlen + ndist) {
    const int symbol = code_huffman.Decode(br);
    if (symbol < 16) {
      lengths[index++] = static_cast<uint8_t>(symbol);
      continue;
    }
    int repeat = 0;
    uint8_t value = 0;
    if (symbol == 16) {
      if (index == 0) Fail("deflate: 直前の符号長がありません");
      value = lengths[index - 1];
      repeat = 3 + br.Bits(2);
    } else if (symbol == 17) {
      repeat = 3 + br.Bits(3);
    } else {
      repeat = 11 + br.Bits(7);
    }
    if (index + repeat > nlen + ndist) Fail("deflate: 符号長の繰り返しが多すぎます");
    while (repeat-- > 0) lengths[index++] = value;
  }

  lencode->Build(lengths, nlen);
  distcode->Build(lengths + nlen, ndist);
}

}  // namespace

std::vector<uint8_t> Inflate(const uint8_t* data, size_t size, size_t expected_size) {
  BitReader br{data, size};
  std::vector<uint8_t> out;
  out.reserve(expected_size);

  for (;;) {
    const int last = br.Bits(1);
    const int type = br.Bits(2);
    if (type == 0) {
      br.AlignToByte();
      if (br.pos + 4 > br.size) Fail("deflate: 無圧縮ブロックのヘッダがありません");
      const uint16_t len = ReadU16(data + br.pos);
      br.pos += 4;  // len と ~len
      if (br.pos + len > br.size) Fail("deflate: 無圧縮ブロックが短すぎます");
      out.insert(out.end(), data + br.pos, data + br.pos + len);
      br.pos += len;
    } else if (type == 1) {
      Huffman lencode, distcode;
      BuildFixedCodes(&lencode, &distcode);
      InflateBlock(br, lencode, distcode, out);
    } else if (type == 2) {
      Huffman lencode, distcode;
      BuildDynamicCodes(br, &lencode, &distcode);
      InflateBlock(br, lencode, distcode, out);
    } else {
      Fail("deflate: 未知のブロック種別です");
    }
    if (last) break;
  }
  return out;
}

uint32_t Crc32(const uint8_t* data, size_t size) {
  static uint32_t table[256];
  static bool ready = false;
  if (!ready) {
    for (uint32_t k = 0; k < 256; ++k) {
      uint32_t c = k;
      for (int bit = 0; bit < 8; ++bit) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      table[k] = c;
    }
    ready = true;
  }
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t k = 0; k < size; ++k) crc = table[(crc ^ data[k]) & 0xff] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

Archive::Archive(std::vector<uint8_t> bytes) : bytes_(std::move(bytes)) {
  ParseCentralDirectory();
}

Archive::Archive(const std::string& utf8_path) {
  const std::filesystem::path path = std::filesystem::u8path(utf8_path);
  std::ifstream in(path, std::ios::binary);
  if (!in) Fail("開けません: " + utf8_path);
  in.seekg(0, std::ios::end);
  const auto size = static_cast<size_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  bytes_.resize(size);
  in.read(reinterpret_cast<char*>(bytes_.data()), static_cast<std::streamsize>(size));
  if (!in) Fail("読めません: " + utf8_path);
  ParseCentralDirectory();
}

void Archive::ParseCentralDirectory() {
  // 末尾から EOCD (End of Central Directory) を探す。コメントは 64KB まで。
  constexpr uint32_t kEocdSignature = 0x06054b50;
  if (bytes_.size() < 22) Fail("ファイルが小さすぎます");

  size_t eocd = 0;
  bool found = false;
  const size_t limit = std::min<size_t>(bytes_.size(), 22 + 65535);
  for (size_t back = 22; back <= limit; ++back) {
    const size_t at = bytes_.size() - back;
    if (ReadU32(&bytes_[at]) == kEocdSignature) {
      eocd = at;
      found = true;
      break;
    }
  }
  if (!found) Fail("EOCD が見つかりません (zip ではないようです)");

  const uint16_t count = ReadU16(&bytes_[eocd + 10]);
  size_t offset = ReadU32(&bytes_[eocd + 16]);

  for (uint16_t k = 0; k < count; ++k) {
    if (offset + 46 > bytes_.size() || ReadU32(&bytes_[offset]) != 0x02014b50) {
      Fail("セントラルディレクトリが壊れています");
    }
    Entry entry;
    entry.method = ReadU16(&bytes_[offset + 10]);
    entry.crc32 = ReadU32(&bytes_[offset + 16]);
    entry.compressed_size = ReadU32(&bytes_[offset + 20]);
    entry.uncompressed_size = ReadU32(&bytes_[offset + 24]);
    const uint16_t name_length = ReadU16(&bytes_[offset + 28]);
    const uint16_t extra_length = ReadU16(&bytes_[offset + 30]);
    const uint16_t comment_length = ReadU16(&bytes_[offset + 32]);
    entry.local_header_offset = ReadU32(&bytes_[offset + 42]);
    entry.name.assign(reinterpret_cast<const char*>(&bytes_[offset + 46]), name_length);
    entries_.push_back(std::move(entry));
    offset += 46 + name_length + extra_length + comment_length;
  }
}

bool Archive::Has(const std::string& name) const {
  for (const Entry& e : entries_) {
    if (e.name == name) return true;
  }
  return false;
}

std::vector<uint8_t> Archive::Read(const std::string& name) const {
  for (const Entry& entry : entries_) {
    if (entry.name != name) continue;

    const size_t local = static_cast<size_t>(entry.local_header_offset);
    if (local + 30 > bytes_.size() || ReadU32(&bytes_[local]) != 0x04034b50) {
      Fail("ローカルヘッダが壊れています: " + name);
    }
    const uint16_t name_length = ReadU16(&bytes_[local + 26]);
    const uint16_t extra_length = ReadU16(&bytes_[local + 28]);
    const size_t start = local + 30 + name_length + extra_length;
    if (start + entry.compressed_size > bytes_.size()) Fail("データが範囲外です: " + name);

    std::vector<uint8_t> out;
    if (entry.method == 0) {
      out.assign(bytes_.begin() + start, bytes_.begin() + start + entry.compressed_size);
    } else if (entry.method == 8) {
      out = Inflate(&bytes_[start], static_cast<size_t>(entry.compressed_size),
                    static_cast<size_t>(entry.uncompressed_size));
    } else {
      Fail("未対応の圧縮方式 " + std::to_string(entry.method) + ": " + name);
    }
    if (out.size() != entry.uncompressed_size) Fail("展開後の大きさが合いません: " + name);
    if (Crc32(out.data(), out.size()) != entry.crc32) Fail("CRC が合いません: " + name);
    return out;
  }
  Fail("見つかりません: " + name);
}

void Write(const std::string& utf8_path,
           const std::vector<std::pair<std::string, std::vector<uint8_t>>>& members) {
  std::vector<uint8_t> out;
  struct Record {
    std::string name;
    uint32_t crc;
    uint32_t size;
    uint32_t offset;
  };
  std::vector<Record> records;

  for (const auto& [name, data] : members) {
    Record record{name, Crc32(data.data(), data.size()), static_cast<uint32_t>(data.size()),
                  static_cast<uint32_t>(out.size())};
    PutU32(out, 0x04034b50);
    PutU16(out, 20);  // 必要バージョン
    PutU16(out, 0);   // フラグ
    PutU16(out, 0);   // 無圧縮
    PutU16(out, 0);   // 時刻
    PutU16(out, 0);   // 日付
    PutU32(out, record.crc);
    PutU32(out, record.size);
    PutU32(out, record.size);
    PutU16(out, static_cast<uint16_t>(name.size()));
    PutU16(out, 0);
    out.insert(out.end(), name.begin(), name.end());
    out.insert(out.end(), data.begin(), data.end());
    records.push_back(std::move(record));
  }

  const uint32_t directory_offset = static_cast<uint32_t>(out.size());
  for (const Record& record : records) {
    PutU32(out, 0x02014b50);
    PutU16(out, 20);  // 作成バージョン
    PutU16(out, 20);  // 必要バージョン
    PutU16(out, 0);
    PutU16(out, 0);
    PutU16(out, 0);
    PutU16(out, 0);
    PutU32(out, record.crc);
    PutU32(out, record.size);
    PutU32(out, record.size);
    PutU16(out, static_cast<uint16_t>(record.name.size()));
    PutU16(out, 0);
    PutU16(out, 0);
    PutU16(out, 0);
    PutU16(out, 0);
    PutU32(out, 0);
    PutU32(out, record.offset);
    out.insert(out.end(), record.name.begin(), record.name.end());
  }
  const uint32_t directory_size = static_cast<uint32_t>(out.size()) - directory_offset;

  PutU32(out, 0x06054b50);
  PutU16(out, 0);
  PutU16(out, 0);
  PutU16(out, static_cast<uint16_t>(records.size()));
  PutU16(out, static_cast<uint16_t>(records.size()));
  PutU32(out, directory_size);
  PutU32(out, directory_offset);
  PutU16(out, 0);

  std::ofstream file(std::filesystem::u8path(utf8_path), std::ios::binary);
  if (!file) Fail("書き込めません: " + utf8_path);
  file.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  if (!file) Fail("書き込みに失敗しました: " + utf8_path);
}

}  // namespace zip
