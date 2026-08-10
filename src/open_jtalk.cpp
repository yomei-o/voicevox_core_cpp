#include "open_jtalk.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "mora_table.h"
#include "phonemes.h"

#ifdef VV_WITH_OPEN_JTALK
// open_jtalk のヘッダは自分で extern "C" を張るので、こちらでは包まない。
// mecab.h は C++ のテンプレートを含むため、包むとコンパイルできなくなる。
// また njd.h / jpcommon.h に依存するヘッダがあるので、並び順も変えられない。
#include "mecab.h"
#include "njd.h"
#include "jpcommon.h"
#include "text2mecab.h"
#include "mecab2njd.h"
#include "njd2jpcommon.h"
#include "njd_set_pronunciation.h"
#include "njd_set_digit.h"
#include "njd_set_accent_phrase.h"
#include "njd_set_accent_type.h"
#include "njd_set_unvoiced_vowel.h"
#include "njd_set_long_vowel.h"
#endif

namespace vv {
namespace {

// ---- フルコンテキストラベルの読み取り ---------------------------------------
//
// 形は p1^p2-p3+p4=p5.../A:a1+a2+a3/B:.../F:f1_f2#f3_f4@f5_f6|f7_f8/.../I:i1-i2@i3+i4&i5-i6|i7+i8/...
// 必要なのは現在の音素 (p3)、モーラ (A)、アクセント句 (F)、呼気段落 (I) だけ。

// "/X:" から次の "/" までを切り出す。
std::string Field(const std::string& label, const char* tag) {
  const size_t start = label.find(tag);
  if (start == std::string::npos) return {};
  const size_t from = start + std::strlen(tag);
  const size_t to = label.find('/', from);
  return label.substr(from, to == std::string::npos ? std::string::npos : to - from);
}

// 区切り文字で分ける。数値が負になりうる a1 のために '-' は区切りに含めない指定もできる。
std::vector<std::string> SplitBy(const std::string& text, const char* delimiters) {
  std::vector<std::string> out;
  std::string current;
  for (const char c : text) {
    if (std::strchr(delimiters, c) != nullptr) {
      out.push_back(current);
      current.clear();
    } else {
      current.push_back(c);
    }
  }
  out.push_back(current);
  return out;
}

int ToInt(const std::string& text, int fallback) {
  if (text.empty() || text == "xx") return fallback;
  try {
    return std::stoi(text);
  } catch (const std::exception&) {
    return fallback;
  }
}

struct LabelInfo {
  std::string phoneme;  // p3
  std::string mora;     // A フィールド (そのまま。"xx+xx+xx" ならモーラ無し)
  std::string accent_phrase;   // F フィールド
  std::string breath_group;    // I フィールド
  bool has_mora = false;
  bool has_accent_phrase = false;
  int mora_position_forward = 0;   // a2
  int mora_position_backward = 0;  // a3
  int accent_position = 0;             // f2
  bool is_interrogative = false;       // f3
  int accent_phrase_position_backward = 0;  // f6
  int breath_group_position_backward = 0;   // i4
};

LabelInfo ParseLabel(const std::string& label) {
  LabelInfo info;

  // p3 は最初の '-' と '+' の間。
  const size_t dash = label.find('-');
  const size_t plus = label.find('+');
  if (dash != std::string::npos && plus != std::string::npos && plus > dash) {
    info.phoneme = label.substr(dash + 1, plus - dash - 1);
  }

  info.mora = Field(label, "/A:");
  info.accent_phrase = Field(label, "/F:");
  info.breath_group = Field(label, "/I:");

  const std::vector<std::string> a = SplitBy(info.mora, "+");
  info.has_mora = a.size() >= 3 && a[1] != "xx";
  if (info.has_mora) {
    info.mora_position_forward = ToInt(a[1], 0);
    info.mora_position_backward = ToInt(a[2], 0);
  }

  const std::vector<std::string> f = SplitBy(info.accent_phrase, "_#@|");
  info.has_accent_phrase = f.size() >= 6 && f[0] != "xx";
  if (info.has_accent_phrase) {
    info.accent_position = ToInt(f[1], 0);
    info.is_interrogative = (f[2] == "1");
    info.accent_phrase_position_backward = ToInt(f[5], 0);
  }

  const std::vector<std::string> i = SplitBy(info.breath_group, "-@+&|");
  if (i.size() >= 4) info.breath_group_position_backward = ToInt(i[3], 0);

  return info;
}

// 子音 + 母音 -> カタカナ。対応が無ければ繋げた文字列をそのまま返す。
std::string MoraToText(const std::string& consonant, const std::string& vowel) {
  // 無声化母音 (A/I/U/E/O) だけ小文字に直してから引く。
  // "N" (撥音) は大文字のまま表に載っているので触らない。
  std::string lower = vowel;
  if (lower.size() == 1 && std::strchr("AIUEO", lower[0]) != nullptr) {
    lower[0] = static_cast<char>(lower[0] - 'A' + 'a');
  }
  for (const MoraEntry& entry : kMoraTable) {
    if (consonant == entry.consonant && lower == entry.vowel) return entry.kana;
  }
  return consonant + lower;
}

Mora MakeMora(const LabelInfo* consonant, const LabelInfo& vowel) {
  Mora mora;
  const std::string consonant_name = consonant ? consonant->phoneme : std::string();
  mora.text = MoraToText(consonant_name, vowel.phoneme);
  mora.consonant = consonant ? PhonemeId(consonant_name) : kNoConsonant;
  mora.consonant_length = 0.f;
  mora.vowel = PhonemeId(vowel.phoneme);
  if (mora.vowel < 0) throw std::runtime_error("未知の音素です: " + vowel.phoneme);
  mora.vowel_length = 0.f;
  mora.pitch = 0.f;
  return mora;
}

std::vector<Mora> MorasOfAccentPhrase(const std::vector<const LabelInfo*>& labels) {
  std::vector<Mora> moras;
  for (size_t begin = 0; begin < labels.size();) {
    // A フィールドが同じものを 1 モーラとしてまとめる。
    size_t end = begin + 1;
    while (end < labels.size() && labels[end]->mora == labels[begin]->mora) ++end;

    std::vector<const LabelInfo*> in_mora;
    for (size_t k = begin; k < end; ++k) {
      if (labels[k]->has_mora) in_mora.push_back(labels[k]);
    }

    if (in_mora.size() == 2) {
      moras.push_back(MakeMora(in_mora[0], *in_mora[1]));
    } else if (in_mora.size() == 1) {
      moras.push_back(MakeMora(nullptr, *in_mora[0]));
    } else if (in_mora.size() > 2) {
      // 位置が振り切れている (49) ときは無視する。それ以外は想定外。
      const bool saturated = in_mora[0]->mora_position_forward == 49 &&
                             in_mora[0]->mora_position_backward == 49;
      if (!saturated) throw std::runtime_error("1 モーラの音素が多すぎます");
    }
    begin = end;
  }
  return moras;
}

}  // namespace

std::vector<AccentPhrase> AccentPhrasesFromLabels(const std::vector<std::string>& labels) {
  std::vector<LabelInfo> parsed;
  parsed.reserve(labels.size());
  for (const std::string& label : labels) parsed.push_back(ParseLabel(label));

  std::vector<AccentPhrase> accent_phrases;
  for (size_t begin = 0; begin < parsed.size();) {
    // 呼気段落とアクセント句が同じものを 1 つのアクセント句としてまとめる。
    size_t end = begin + 1;
    while (end < parsed.size() && parsed[end].breath_group == parsed[begin].breath_group &&
           parsed[end].accent_phrase == parsed[begin].accent_phrase) {
      ++end;
    }

    std::vector<const LabelInfo*> group;
    for (size_t k = begin; k < end; ++k) group.push_back(&parsed[k]);

    std::vector<Mora> moras = MorasOfAccentPhrase(group);
    if (!moras.empty() && parsed[begin].has_accent_phrase) {
      AccentPhrase ap;
      // 呼気段落の最後のアクセント句で、かつ最後の呼気段落でないなら、後ろは無音になる。
      if (parsed[begin].accent_phrase_position_backward == 1 &&
          parsed[begin].breath_group_position_backward != 1) {
        Mora pause;
        pause.text = u8"、";
        pause.consonant = kNoConsonant;
        pause.vowel = PhonemeId("pau");
        ap.pause_mora = pause;
      }
      ap.accent = std::min<size_t>(static_cast<size_t>(std::max(parsed[begin].accent_position, 0)),
                                   moras.size());
      ap.is_interrogative = parsed[begin].is_interrogative;
      ap.moras = std::move(moras);
      accent_phrases.push_back(std::move(ap));
    }
    begin = end;
  }
  return accent_phrases;
}

#ifdef VV_WITH_OPEN_JTALK

struct OpenJtalk::Impl {
  Mecab mecab{};
  NJD njd{};
  JPCommon jpcommon{};
  bool ready = false;

  ~Impl() {
    if (!ready) return;
    JPCommon_clear(&jpcommon);
    NJD_clear(&njd);
    Mecab_clear(&mecab);
  }
};

bool OpenJtalk::available() { return true; }

OpenJtalk::OpenJtalk(const std::string& dic_dir) : impl_(std::make_unique<Impl>()) {
  Mecab_initialize(&impl_->mecab);
  NJD_initialize(&impl_->njd);
  JPCommon_initialize(&impl_->jpcommon);
  impl_->ready = true;

  if (Mecab_load(&impl_->mecab, dic_dir.c_str()) != 1) {
    throw std::runtime_error("OpenJTalk の辞書を読めません: " + dic_dir);
  }
}

OpenJtalk::~OpenJtalk() = default;

std::vector<std::string> OpenJtalk::ExtractFullContext(const std::string& text) {
  // text2mecab は出力先の大きさを受け取るので、入力に合わせて広めに取る。
  std::vector<char> buffer(std::max<size_t>(text.size() * 4 + 1, 1024));
  const text2mecab_result_t result = text2mecab(buffer.data(), buffer.size(), text.c_str());
  if (result != TEXT2MECAB_RESULT_SUCCESS) {
    throw std::runtime_error("OpenJTalk: テキストを変換できません");
  }

  std::vector<std::string> labels;
  if (Mecab_analysis(&impl_->mecab, buffer.data()) == 1) {
    mecab2njd(&impl_->njd, Mecab_get_feature(&impl_->mecab), Mecab_get_size(&impl_->mecab));
    njd_set_pronunciation(&impl_->njd);
    njd_set_digit(&impl_->njd);
    njd_set_accent_phrase(&impl_->njd);
    njd_set_accent_type(&impl_->njd);
    njd_set_unvoiced_vowel(&impl_->njd);
    njd_set_long_vowel(&impl_->njd);
    njd2jpcommon(&impl_->jpcommon, &impl_->njd);
    JPCommon_make_label(&impl_->jpcommon);

    const int size = JPCommon_get_label_size(&impl_->jpcommon);
    char** features = JPCommon_get_label_feature(&impl_->jpcommon);
    for (int k = 0; k < size; ++k) labels.emplace_back(features[k]);
  }

  JPCommon_refresh(&impl_->jpcommon);
  NJD_refresh(&impl_->njd);
  Mecab_refresh(&impl_->mecab);
  return labels;
}

#else  // VV_WITH_OPEN_JTALK

struct OpenJtalk::Impl {};

bool OpenJtalk::available() { return false; }

OpenJtalk::OpenJtalk(const std::string&) {
  throw std::runtime_error(
      "この版は OpenJTalk 無しでビルドされています "
      "(cmake -DVV_WITH_OPEN_JTALK=ON で有効にしてください)");
}

OpenJtalk::~OpenJtalk() = default;

std::vector<std::string> OpenJtalk::ExtractFullContext(const std::string&) { return {}; }

#endif  // VV_WITH_OPEN_JTALK

std::vector<AccentPhrase> OpenJtalk::CreateAccentPhrases(const std::string& text) {
  return AccentPhrasesFromLabels(ExtractFullContext(text));
}

}  // namespace vv
