// AquesTalk風記法のパーサ。
//
//   記号:  '  アクセント核    /  ポーズ無しの句切り    、 ポーズ有りの句切り
//          _  直後のモーラを無声化                   ？ 句末に付けて疑問形
//   例:    "コンニチワ'/ズンダモンナ'ノダ"
//
// Open JTalk を使わずに読み・アクセントを与えられるので、辞書無しで動く。
#pragma once

#include <string>
#include <vector>

#include "query.h"

namespace vv {

// 失敗時は std::runtime_error。
std::vector<AccentPhrase> ParseKana(const std::string& kana);

}  // namespace vv
