// voicevox_core 0.16.4 の C API 互換の実装。
//
// ヘッダ (include/voicevox_core.h) は本家のものをそのまま使っているので、
// 既存のコードはリンクし直すだけで動く。中身は ONNX Runtime ではなく
// src/onnx/ の自前エンジンが回す。
//
// 実装していないもの (呼ぶとエラーコードが返り、標準エラーに理由が出る):
//   - 歌唱合成 (voicevox_synthesizer_*_sing_* / frame_synthesis)
//   - ユーザー辞書 (voicevox_user_dict_*)
//   - voicevox_ensure_compatible とスコア関係の検証
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "audio_query.h"
#include "open_jtalk.h"
#include "ops.h"
#include "synthesizer.h"
#include "voicevox_core.h"

namespace {

// 詳細なエラーは戻り値のコードに乗らないので、標準エラーに出す
// (本家もログに出す作りになっている)。
void ReportError(const char* where, const std::exception& e) {
  std::fprintf(stderr, "[voicevox_core_cpp] %s: %s\n", where, e.what());
}

void ReportUnsupported(const char* where) {
  std::fprintf(stderr, "[voicevox_core_cpp] %s: この実装では未対応です\n", where);
}

// 呼び出し側が voicevox_json_free / voicevox_wav_free で解放するので malloc で確保する。
char* DuplicateJson(const std::string& text) {
  char* out = static_cast<char*>(std::malloc(text.size() + 1));
  if (!out) return nullptr;
  std::memcpy(out, text.c_str(), text.size() + 1);
  return out;
}

uint8_t* DuplicateBytes(const std::vector<uint8_t>& bytes) {
  uint8_t* out = static_cast<uint8_t*>(std::malloc(bytes.size()));
  if (!out) return nullptr;
  std::memcpy(out, bytes.data(), bytes.size());
  return out;
}

template <typename Fn>
VoicevoxResultCode Guard(const char* where, VoicevoxResultCode on_error, Fn&& body) {
  try {
    return body();
  } catch (const std::exception& e) {
    ReportError(where, e);
    return on_error;
  }
}

}  // namespace

// ---- 不透明な型 -------------------------------------------------------------

// 推論バックエンド。本家は ONNX Runtime の実体を指すが、こちらは自前エンジンの
// 目印でしかないので中身は空。
struct VoicevoxOnnxruntime {
  int reserved = 0;
};

struct OpenJtalkRc {
  std::shared_ptr<vv::OpenJtalk> open_jtalk;
};

struct VoicevoxVoiceModelFile {
  std::shared_ptr<vv::VoiceModel> model;
};

struct VoicevoxSynthesizer {
  std::unique_ptr<vv::Synthesizer> synthesizer;
  bool gpu_mode = false;
};

struct VoicevoxUserDict {
  int reserved = 0;
};

namespace {

VoicevoxOnnxruntime& TheOnnxruntime() {
  static VoicevoxOnnxruntime instance;
  return instance;
}

vv::Synthesizer& Inner(const VoicevoxSynthesizer* synthesizer) {
  return *const_cast<VoicevoxSynthesizer*>(synthesizer)->synthesizer;
}

vv::VoiceModelId ToModelId(VoicevoxVoiceModelId id) {
  vv::VoiceModelId out{};
  std::memcpy(out.data(), *id, out.size());
  return out;
}

}  // namespace

extern "C" {

// ---- バージョンと ONNX Runtime ---------------------------------------------

const char* voicevox_get_version(void) { return "0.16.4-cpp"; }

const char* voicevox_get_onnxruntime_lib_versioned_filename(void) {
  // 実際には何も読み込まないが、本家と同じ名前を返しておく。
#if defined(_WIN32)
  return "voicevox_onnxruntime.dll";
#elif defined(__APPLE__)
  return "libvoicevox_onnxruntime.1.17.3.dylib";
#else
  return "libvoicevox_onnxruntime.so.1.17.3";
#endif
}

const char* voicevox_get_onnxruntime_lib_unversioned_filename(void) {
#if defined(_WIN32)
  return "voicevox_onnxruntime.dll";
#elif defined(__APPLE__)
  return "libvoicevox_onnxruntime.dylib";
#else
  return "libvoicevox_onnxruntime.so";
#endif
}

struct VoicevoxLoadOnnxruntimeOptions voicevox_make_default_load_onnxruntime_options(void) {
  VoicevoxLoadOnnxruntimeOptions options{};
  options.filename = voicevox_get_onnxruntime_lib_versioned_filename();
  return options;
}

const struct VoicevoxOnnxruntime* voicevox_onnxruntime_get(void) { return &TheOnnxruntime(); }

VoicevoxResultCode voicevox_onnxruntime_load_once(struct VoicevoxLoadOnnxruntimeOptions options,
                                                  const struct VoicevoxOnnxruntime** out) {
  // 自前エンジンが組み込まれているので、共有ライブラリは読み込まない。
  (void)options;
  if (out) *out = &TheOnnxruntime();
  return VOICEVOX_RESULT_OK;
}

VoicevoxResultCode voicevox_onnxruntime_init_once(const struct VoicevoxOnnxruntime** out) {
  if (out) *out = &TheOnnxruntime();
  return VOICEVOX_RESULT_OK;
}

VoicevoxResultCode voicevox_onnxruntime_create_supported_devices_json(
    const struct VoicevoxOnnxruntime* onnxruntime, char** output) {
  (void)onnxruntime;
  if (!output) return VOICEVOX_RESULT_GET_SUPPORTED_DEVICES_ERROR;
  *output = DuplicateJson(R"({"cpu":true,"cuda":false,"dml":false})");
  return *output ? VOICEVOX_RESULT_OK : VOICEVOX_RESULT_GET_SUPPORTED_DEVICES_ERROR;
}

// ---- OpenJTalk --------------------------------------------------------------

VoicevoxResultCode voicevox_open_jtalk_rc_new(const char* open_jtalk_dic_dir,
                                              struct OpenJtalkRc** out_open_jtalk) {
  return Guard("voicevox_open_jtalk_rc_new",
               VOICEVOX_RESULT_NOT_LOADED_OPENJTALK_DICT_ERROR, [&] {
                 auto rc = std::make_unique<OpenJtalkRc>();
                 rc->open_jtalk = std::make_shared<vv::OpenJtalk>(open_jtalk_dic_dir);
                 *out_open_jtalk = rc.release();
                 return VOICEVOX_RESULT_OK;
               });
}

VoicevoxResultCode voicevox_open_jtalk_rc_use_user_dict(const struct OpenJtalkRc* open_jtalk,
                                                        const struct VoicevoxUserDict* user_dict) {
  (void)open_jtalk;
  (void)user_dict;
  ReportUnsupported("voicevox_open_jtalk_rc_use_user_dict");
  return VOICEVOX_RESULT_USE_USER_DICT_ERROR;
}

VoicevoxResultCode voicevox_open_jtalk_rc_analyze(const struct OpenJtalkRc* open_jtalk,
                                                  const char* text,
                                                  char** output_accent_phrases_json) {
  return Guard("voicevox_open_jtalk_rc_analyze", VOICEVOX_RESULT_ANALYZE_TEXT_ERROR, [&] {
    const std::vector<vv::AccentPhrase> accent_phrases =
        open_jtalk->open_jtalk->CreateAccentPhrases(text);
    *output_accent_phrases_json = DuplicateJson(vv::ToJson(accent_phrases));
    return VOICEVOX_RESULT_OK;
  });
}

void voicevox_open_jtalk_rc_delete(struct OpenJtalkRc* open_jtalk) { delete open_jtalk; }

// ---- 音声モデル -------------------------------------------------------------

VoicevoxResultCode voicevox_voice_model_file_open(const char* path,
                                                  struct VoicevoxVoiceModelFile** out_model) {
  return Guard("voicevox_voice_model_file_open", VOICEVOX_RESULT_OPEN_ZIP_FILE_ERROR, [&] {
    auto file = std::make_unique<VoicevoxVoiceModelFile>();
    file->model = std::make_shared<vv::VoiceModel>(std::string(path));
    *out_model = file.release();
    return VOICEVOX_RESULT_OK;
  });
}

void voicevox_voice_model_file_id(const struct VoicevoxVoiceModelFile* model,
                                  uint8_t (*output_voice_model_id)[16]) {
  std::memcpy(*output_voice_model_id, model->model->id().data(), 16);
}

char* voicevox_voice_model_file_create_metas_json(const struct VoicevoxVoiceModelFile* model) {
  return DuplicateJson(model->model->metas_json());
}

void voicevox_voice_model_file_delete(struct VoicevoxVoiceModelFile* model) { delete model; }

// ---- Synthesizer ------------------------------------------------------------

struct VoicevoxInitializeOptions voicevox_make_default_initialize_options(void) {
  VoicevoxInitializeOptions options{};
  options.acceleration_mode = VOICEVOX_ACCELERATION_MODE_AUTO;
  options.cpu_num_threads = 0;
  return options;
}

VoicevoxResultCode voicevox_synthesizer_new(const struct VoicevoxOnnxruntime* onnxruntime,
                                            const struct OpenJtalkRc* open_jtalk,
                                            struct VoicevoxInitializeOptions options,
                                            struct VoicevoxSynthesizer** out_synthesizer) {
  return Guard("voicevox_synthesizer_new", VOICEVOX_RESULT_INIT_INFERENCE_RUNTIME_ERROR, [&] {
    (void)onnxruntime;
    if (options.acceleration_mode == VOICEVOX_ACCELERATION_MODE_GPU) {
      ReportUnsupported("voicevox_synthesizer_new (GPU)");
      return VOICEVOX_RESULT_GPU_SUPPORT_ERROR;
    }
    if (options.cpu_num_threads != 0) {
      onnx::ops::SetThreadCount(options.cpu_num_threads);
    }

    auto wrapper = std::make_unique<VoicevoxSynthesizer>();
    wrapper->synthesizer = std::make_unique<vv::Synthesizer>();
    if (open_jtalk) wrapper->synthesizer->set_open_jtalk(open_jtalk->open_jtalk);
    *out_synthesizer = wrapper.release();
    return VOICEVOX_RESULT_OK;
  });
}

void voicevox_synthesizer_delete(struct VoicevoxSynthesizer* synthesizer) { delete synthesizer; }

VoicevoxResultCode voicevox_synthesizer_load_voice_model(
    const struct VoicevoxSynthesizer* synthesizer, const struct VoicevoxVoiceModelFile* model) {
  return Guard("voicevox_synthesizer_load_voice_model",
               VOICEVOX_RESULT_MODEL_ALREADY_LOADED_ERROR, [&] {
                 Inner(synthesizer).LoadVoiceModel(model->model);
                 return VOICEVOX_RESULT_OK;
               });
}

VoicevoxResultCode voicevox_synthesizer_unload_voice_model(
    const struct VoicevoxSynthesizer* synthesizer, VoicevoxVoiceModelId model_id) {
  return Guard("voicevox_synthesizer_unload_voice_model", VOICEVOX_RESULT_MODEL_NOT_FOUND_ERROR,
               [&] {
                 Inner(synthesizer).UnloadVoiceModel(ToModelId(model_id));
                 return VOICEVOX_RESULT_OK;
               });
}

const struct VoicevoxOnnxruntime* voicevox_synthesizer_get_onnxruntime(
    const struct VoicevoxSynthesizer* synthesizer) {
  (void)synthesizer;
  return &TheOnnxruntime();
}

bool voicevox_synthesizer_is_gpu_mode(const struct VoicevoxSynthesizer* synthesizer) {
  return synthesizer->gpu_mode;
}

bool voicevox_synthesizer_is_loaded_voice_model(const struct VoicevoxSynthesizer* synthesizer,
                                                VoicevoxVoiceModelId model_id) {
  return Inner(synthesizer).IsLoadedVoiceModel(ToModelId(model_id));
}

char* voicevox_synthesizer_create_metas_json(const struct VoicevoxSynthesizer* synthesizer) {
  try {
    return DuplicateJson(Inner(synthesizer).CreateMetasJson());
  } catch (const std::exception& e) {
    ReportError("voicevox_synthesizer_create_metas_json", e);
    return DuplicateJson("[]");
  }
}

// ---- クエリの生成 -----------------------------------------------------------

namespace {

// スタイルが無いときは専用のコードを返したいので、先に見ておく。
bool StyleMissing(const struct VoicevoxSynthesizer* synthesizer, VoicevoxStyleId style_id) {
  return !Inner(synthesizer).IsLoadedStyle(static_cast<int>(style_id));
}

}  // namespace

VoicevoxResultCode voicevox_synthesizer_create_audio_query_from_kana(
    const struct VoicevoxSynthesizer* synthesizer, const char* kana, VoicevoxStyleId style_id,
    char** output_audio_query_json) {
  if (StyleMissing(synthesizer, style_id)) return VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR;
  return Guard("voicevox_synthesizer_create_audio_query_from_kana",
               VOICEVOX_RESULT_PARSE_KANA_ERROR, [&] {
                 const vv::AudioQuery query = Inner(synthesizer)
                                                  .CreateAudioQueryFromKana(
                                                      kana, static_cast<int>(style_id));
                 *output_audio_query_json = DuplicateJson(vv::ToJson(query));
                 return VOICEVOX_RESULT_OK;
               });
}

VoicevoxResultCode voicevox_synthesizer_create_audio_query(
    const struct VoicevoxSynthesizer* synthesizer, const char* text, VoicevoxStyleId style_id,
    char** output_audio_query_json) {
  if (StyleMissing(synthesizer, style_id)) return VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR;
  if (!Inner(synthesizer).has_open_jtalk()) {
    ReportUnsupported("voicevox_synthesizer_create_audio_query (OpenJTalk 未設定)");
    return VOICEVOX_RESULT_NOT_LOADED_OPENJTALK_DICT_ERROR;
  }
  return Guard("voicevox_synthesizer_create_audio_query", VOICEVOX_RESULT_ANALYZE_TEXT_ERROR, [&] {
    const vv::AudioQuery query =
        Inner(synthesizer).CreateAudioQuery(text, static_cast<int>(style_id));
    *output_audio_query_json = DuplicateJson(vv::ToJson(query));
    return VOICEVOX_RESULT_OK;
  });
}

VoicevoxResultCode voicevox_synthesizer_create_accent_phrases_from_kana(
    const struct VoicevoxSynthesizer* synthesizer, const char* kana, VoicevoxStyleId style_id,
    char** output_accent_phrases_json) {
  if (StyleMissing(synthesizer, style_id)) return VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR;
  return Guard("voicevox_synthesizer_create_accent_phrases_from_kana",
               VOICEVOX_RESULT_PARSE_KANA_ERROR, [&] {
                 const std::vector<vv::AccentPhrase> accent_phrases =
                     Inner(synthesizer)
                         .CreateAccentPhrasesFromKana(kana, static_cast<int>(style_id));
                 *output_accent_phrases_json = DuplicateJson(vv::ToJson(accent_phrases));
                 return VOICEVOX_RESULT_OK;
               });
}

VoicevoxResultCode voicevox_synthesizer_create_accent_phrases(
    const struct VoicevoxSynthesizer* synthesizer, const char* text, VoicevoxStyleId style_id,
    char** output_accent_phrases_json) {
  if (StyleMissing(synthesizer, style_id)) return VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR;
  if (!Inner(synthesizer).has_open_jtalk()) {
    ReportUnsupported("voicevox_synthesizer_create_accent_phrases (OpenJTalk 未設定)");
    return VOICEVOX_RESULT_NOT_LOADED_OPENJTALK_DICT_ERROR;
  }
  return Guard("voicevox_synthesizer_create_accent_phrases", VOICEVOX_RESULT_ANALYZE_TEXT_ERROR,
               [&] {
                 const std::vector<vv::AccentPhrase> accent_phrases =
                     Inner(synthesizer).CreateAccentPhrases(text, static_cast<int>(style_id));
                 *output_accent_phrases_json = DuplicateJson(vv::ToJson(accent_phrases));
                 return VOICEVOX_RESULT_OK;
               });
}

namespace {

using ReplaceFn = void (vv::Synthesizer::*)(std::vector<vv::AccentPhrase>*, int);

VoicevoxResultCode ReplaceCommon(const char* where, const struct VoicevoxSynthesizer* synthesizer,
                                 const char* accent_phrases_json, VoicevoxStyleId style_id,
                                 char** output, ReplaceFn replace) {
  if (StyleMissing(synthesizer, style_id)) return VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR;
  return Guard(where, VOICEVOX_RESULT_INVALID_ACCENT_PHRASE_ERROR, [&] {
    std::vector<vv::AccentPhrase> accent_phrases = vv::AccentPhrasesFromJson(accent_phrases_json);
    (Inner(synthesizer).*replace)(&accent_phrases, static_cast<int>(style_id));
    *output = DuplicateJson(vv::ToJson(accent_phrases));
    return VOICEVOX_RESULT_OK;
  });
}

}  // namespace

VoicevoxResultCode voicevox_synthesizer_replace_mora_data(
    const struct VoicevoxSynthesizer* synthesizer, const char* accent_phrases_json,
    VoicevoxStyleId style_id, char** output_accent_phrases_json) {
  return ReplaceCommon("voicevox_synthesizer_replace_mora_data", synthesizer, accent_phrases_json,
                       style_id, output_accent_phrases_json, &vv::Synthesizer::ReplaceMoraData);
}

VoicevoxResultCode voicevox_synthesizer_replace_phoneme_length(
    const struct VoicevoxSynthesizer* synthesizer, const char* accent_phrases_json,
    VoicevoxStyleId style_id, char** output_accent_phrases_json) {
  return ReplaceCommon("voicevox_synthesizer_replace_phoneme_length", synthesizer,
                       accent_phrases_json, style_id, output_accent_phrases_json,
                       &vv::Synthesizer::ReplacePhonemeLength);
}

VoicevoxResultCode voicevox_synthesizer_replace_mora_pitch(
    const struct VoicevoxSynthesizer* synthesizer, const char* accent_phrases_json,
    VoicevoxStyleId style_id, char** output_accent_phrases_json) {
  return ReplaceCommon("voicevox_synthesizer_replace_mora_pitch", synthesizer, accent_phrases_json,
                       style_id, output_accent_phrases_json, &vv::Synthesizer::ReplaceMoraPitch);
}

VoicevoxResultCode voicevox_audio_query_create_from_accent_phrases(
    const char* accent_phrases_json, char** output_audio_query_json) {
  return Guard("voicevox_audio_query_create_from_accent_phrases",
               VOICEVOX_RESULT_INVALID_ACCENT_PHRASE_ERROR, [&] {
                 vv::AudioQuery query;
                 query.accent_phrases = vv::AccentPhrasesFromJson(accent_phrases_json);
                 *output_audio_query_json = DuplicateJson(vv::ToJson(query));
                 return VOICEVOX_RESULT_OK;
               });
}

// ---- 合成 -------------------------------------------------------------------

struct VoicevoxSynthesisOptions voicevox_make_default_synthesis_options(void) {
  VoicevoxSynthesisOptions options{};
  options.enable_interrogative_upspeak = false;
  return options;
}

struct VoicevoxTtsOptions voicevox_make_default_tts_options(void) {
  VoicevoxTtsOptions options{};
  options.enable_interrogative_upspeak = true;
  return options;
}

VoicevoxResultCode voicevox_synthesizer_synthesis(const struct VoicevoxSynthesizer* synthesizer,
                                                  const char* audio_query_json,
                                                  VoicevoxStyleId style_id,
                                                  struct VoicevoxSynthesisOptions options,
                                                  uintptr_t* output_wav_length,
                                                  uint8_t** output_wav) {
  if (StyleMissing(synthesizer, style_id)) return VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR;
  return Guard("voicevox_synthesizer_synthesis", VOICEVOX_RESULT_RUN_MODEL_ERROR, [&] {
    const vv::AudioQuery query = vv::AudioQueryFromJson(audio_query_json);
    const std::vector<uint8_t> wav = Inner(synthesizer)
                                         .SynthesisWav(query, static_cast<int>(style_id),
                                                       options.enable_interrogative_upspeak);
    *output_wav_length = wav.size();
    *output_wav = DuplicateBytes(wav);
    return VOICEVOX_RESULT_OK;
  });
}

VoicevoxResultCode voicevox_synthesizer_tts_from_kana(const struct VoicevoxSynthesizer* synthesizer,
                                                      const char* kana, VoicevoxStyleId style_id,
                                                      struct VoicevoxTtsOptions options,
                                                      uintptr_t* output_wav_length,
                                                      uint8_t** output_wav) {
  if (StyleMissing(synthesizer, style_id)) return VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR;
  return Guard("voicevox_synthesizer_tts_from_kana", VOICEVOX_RESULT_PARSE_KANA_ERROR, [&] {
    const std::vector<uint8_t> wav = Inner(synthesizer)
                                         .TtsFromKana(kana, static_cast<int>(style_id),
                                                      options.enable_interrogative_upspeak);
    *output_wav_length = wav.size();
    *output_wav = DuplicateBytes(wav);
    return VOICEVOX_RESULT_OK;
  });
}

VoicevoxResultCode voicevox_synthesizer_tts(const struct VoicevoxSynthesizer* synthesizer,
                                            const char* text, VoicevoxStyleId style_id,
                                            struct VoicevoxTtsOptions options,
                                            uintptr_t* output_wav_length, uint8_t** output_wav) {
  if (StyleMissing(synthesizer, style_id)) return VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR;
  if (!Inner(synthesizer).has_open_jtalk()) {
    ReportUnsupported("voicevox_synthesizer_tts (OpenJTalk 未設定)");
    return VOICEVOX_RESULT_NOT_LOADED_OPENJTALK_DICT_ERROR;
  }
  return Guard("voicevox_synthesizer_tts", VOICEVOX_RESULT_ANALYZE_TEXT_ERROR, [&] {
    const std::vector<uint8_t> wav = Inner(synthesizer)
                                         .Tts(text, static_cast<int>(style_id),
                                              options.enable_interrogative_upspeak);
    *output_wav_length = wav.size();
    *output_wav = DuplicateBytes(wav);
    return VOICEVOX_RESULT_OK;
  });
}

// ---- 検証 -------------------------------------------------------------------

VoicevoxResultCode voicevox_audio_query_validate(const char* audio_query_json) {
  return Guard("voicevox_audio_query_validate", VOICEVOX_RESULT_INVALID_AUDIO_QUERY_ERROR, [&] {
    const vv::AudioQuery query = vv::AudioQueryFromJson(audio_query_json);
    if (query.output_sampling_rate == 0 || query.output_sampling_rate % 24000 != 0) {
      return VOICEVOX_RESULT_INVALID_AUDIO_QUERY_ERROR;
    }
    return VOICEVOX_RESULT_OK;
  });
}

VoicevoxResultCode voicevox_accent_phrase_validate(const char* accent_phrase_json) {
  return Guard("voicevox_accent_phrase_validate", VOICEVOX_RESULT_INVALID_ACCENT_PHRASE_ERROR,
               [&] {
                 const vv::AccentPhrase ap = vv::AccentPhraseFromJson(accent_phrase_json);
                 if (ap.moras.empty() || ap.accent > ap.moras.size()) {
                   return VOICEVOX_RESULT_INVALID_ACCENT_PHRASE_ERROR;
                 }
                 return VOICEVOX_RESULT_OK;
               });
}

VoicevoxResultCode voicevox_mora_validate(const char* mora_json) {
  return Guard("voicevox_mora_validate", VOICEVOX_RESULT_INVALID_MORA_ERROR, [&] {
    vv::MoraFromJson(mora_json);
    return VOICEVOX_RESULT_OK;
  });
}

VoicevoxResultCode voicevox_score_validate(const char* score_json) {
  (void)score_json;
  ReportUnsupported("voicevox_score_validate");
  return VOICEVOX_RESULT_INVALID_SCORE_ERROR;
}

VoicevoxResultCode voicevox_note_validate(const char* note_json) {
  (void)note_json;
  ReportUnsupported("voicevox_note_validate");
  return VOICEVOX_RESULT_INVALID_NOTE_ERROR;
}

VoicevoxResultCode voicevox_frame_audio_query_validate(const char* frame_audio_query_json) {
  (void)frame_audio_query_json;
  ReportUnsupported("voicevox_frame_audio_query_validate");
  return VOICEVOX_RESULT_INVALID_FRAME_AUDIO_QUERY_ERROR;
}

VoicevoxResultCode voicevox_frame_phoneme_validate(const char* frame_phoneme_json) {
  (void)frame_phoneme_json;
  ReportUnsupported("voicevox_frame_phoneme_validate");
  return VOICEVOX_RESULT_INVALID_FRAME_PHONEME_ERROR;
}

VoicevoxResultCode voicevox_ensure_compatible(const char* score_json,
                                              const char* frame_audio_query_json) {
  (void)score_json;
  (void)frame_audio_query_json;
  ReportUnsupported("voicevox_ensure_compatible");
  return VOICEVOX_RESULT_INCOMPATIBLE_QUERIES_ERROR;
}

// ---- 歌唱合成 (未対応) ------------------------------------------------------

VoicevoxResultCode voicevox_synthesizer_create_sing_frame_audio_query(
    const struct VoicevoxSynthesizer* synthesizer, const char* score_json,
    VoicevoxStyleId style_id, char** output_frame_audio_query_json) {
  (void)synthesizer; (void)score_json; (void)style_id; (void)output_frame_audio_query_json;
  ReportUnsupported("voicevox_synthesizer_create_sing_frame_audio_query");
  return VOICEVOX_RESULT_MODEL_NOT_FOUND_ERROR;
}

VoicevoxResultCode voicevox_synthesizer_create_sing_frame_f0(
    const struct VoicevoxSynthesizer* synthesizer, const char* score_json,
    const char* frame_audio_query_json, VoicevoxStyleId style_id, char** output_f0_json) {
  (void)synthesizer; (void)score_json; (void)frame_audio_query_json; (void)style_id;
  (void)output_f0_json;
  ReportUnsupported("voicevox_synthesizer_create_sing_frame_f0");
  return VOICEVOX_RESULT_MODEL_NOT_FOUND_ERROR;
}

VoicevoxResultCode voicevox_synthesizer_create_sing_frame_volume(
    const struct VoicevoxSynthesizer* synthesizer, const char* score_json,
    const char* frame_audio_query_json, VoicevoxStyleId style_id, char** output_volume_json) {
  (void)synthesizer; (void)score_json; (void)frame_audio_query_json; (void)style_id;
  (void)output_volume_json;
  ReportUnsupported("voicevox_synthesizer_create_sing_frame_volume");
  return VOICEVOX_RESULT_MODEL_NOT_FOUND_ERROR;
}

VoicevoxResultCode voicevox_synthesizer_frame_synthesis(
    const struct VoicevoxSynthesizer* synthesizer, const char* frame_audio_query_json,
    VoicevoxStyleId style_id, uintptr_t* output_wav_length, uint8_t** output_wav) {
  (void)synthesizer; (void)frame_audio_query_json; (void)style_id; (void)output_wav_length;
  (void)output_wav;
  ReportUnsupported("voicevox_synthesizer_frame_synthesis");
  return VOICEVOX_RESULT_MODEL_NOT_FOUND_ERROR;
}

// ---- ユーザー辞書 (未対応) --------------------------------------------------

struct VoicevoxUserDictWord voicevox_user_dict_word_make(const char* surface,
                                                         const char* pronunciation,
                                                         uintptr_t accent_type) {
  VoicevoxUserDictWord word{};
  word.surface = surface;
  word.pronunciation = pronunciation;
  word.accent_type = accent_type;
  word.word_type = VOICEVOX_USER_DICT_WORD_TYPE_COMMON_NOUN;
  word.priority = 5;
  return word;
}

struct VoicevoxUserDict* voicevox_user_dict_new(void) { return new VoicevoxUserDict(); }

VoicevoxResultCode voicevox_user_dict_load(const struct VoicevoxUserDict* user_dict,
                                           const char* dict_path) {
  (void)user_dict; (void)dict_path;
  ReportUnsupported("voicevox_user_dict_load");
  return VOICEVOX_RESULT_LOAD_USER_DICT_ERROR;
}

VoicevoxResultCode voicevox_user_dict_add_word(const struct VoicevoxUserDict* user_dict,
                                               const struct VoicevoxUserDictWord* word,
                                               uint8_t (*output_word_uuid)[16]) {
  (void)user_dict; (void)word; (void)output_word_uuid;
  ReportUnsupported("voicevox_user_dict_add_word");
  return VOICEVOX_RESULT_INVALID_USER_DICT_WORD_ERROR;
}

VoicevoxResultCode voicevox_user_dict_update_word(const struct VoicevoxUserDict* user_dict,
                                                  const uint8_t (*word_uuid)[16],
                                                  const struct VoicevoxUserDictWord* word) {
  (void)user_dict; (void)word_uuid; (void)word;
  ReportUnsupported("voicevox_user_dict_update_word");
  return VOICEVOX_RESULT_USER_DICT_WORD_NOT_FOUND_ERROR;
}

VoicevoxResultCode voicevox_user_dict_remove_word(const struct VoicevoxUserDict* user_dict,
                                                  const uint8_t (*word_uuid)[16]) {
  (void)user_dict; (void)word_uuid;
  ReportUnsupported("voicevox_user_dict_remove_word");
  return VOICEVOX_RESULT_USER_DICT_WORD_NOT_FOUND_ERROR;
}

VoicevoxResultCode voicevox_user_dict_to_json(const struct VoicevoxUserDict* user_dict,
                                              char** output_json) {
  (void)user_dict;
  if (output_json) *output_json = DuplicateJson("{}");
  return VOICEVOX_RESULT_OK;
}

VoicevoxResultCode voicevox_user_dict_import(const struct VoicevoxUserDict* user_dict,
                                             const struct VoicevoxUserDict* other_dict) {
  (void)user_dict; (void)other_dict;
  ReportUnsupported("voicevox_user_dict_import");
  return VOICEVOX_RESULT_USE_USER_DICT_ERROR;
}

VoicevoxResultCode voicevox_user_dict_save(const struct VoicevoxUserDict* user_dict,
                                           const char* path) {
  (void)user_dict; (void)path;
  ReportUnsupported("voicevox_user_dict_save");
  return VOICEVOX_RESULT_SAVE_USER_DICT_ERROR;
}

void voicevox_user_dict_delete(struct VoicevoxUserDict* user_dict) { delete user_dict; }

// ---- 後始末とエラーメッセージ -----------------------------------------------

void voicevox_json_free(char* json) { std::free(json); }

void voicevox_wav_free(uint8_t* wav) { std::free(wav); }

const char* voicevox_error_result_to_message(VoicevoxResultCode result_code) {
  switch (result_code) {
    case VOICEVOX_RESULT_OK: return "エラーが発生しませんでした";
    case VOICEVOX_RESULT_NOT_LOADED_OPENJTALK_DICT_ERROR:
      return "OpenJTalkの辞書が読み込まれていません";
    case VOICEVOX_RESULT_GET_SUPPORTED_DEVICES_ERROR: return "サポートされているデバイス情報取得中にエラーが発生しました";
    case VOICEVOX_RESULT_GPU_SUPPORT_ERROR: return "GPUモードがサポートされていません";
    case VOICEVOX_RESULT_INIT_INFERENCE_RUNTIME_ERROR: return "推論ランタイムの初期化に失敗しました";
    case VOICEVOX_RESULT_STYLE_NOT_FOUND_ERROR: return "指定されたスタイルIDに対するスタイルが見つかりませんでした";
    case VOICEVOX_RESULT_MODEL_NOT_FOUND_ERROR: return "指定された音声モデルIDに対する音声モデルが見つかりませんでした";
    case VOICEVOX_RESULT_RUN_MODEL_ERROR: return "推論に失敗しました";
    case VOICEVOX_RESULT_ANALYZE_TEXT_ERROR: return "入力テキストの解析に失敗しました";
    case VOICEVOX_RESULT_INVALID_UTF8_INPUT_ERROR: return "入力テキストが無効なUTF-8データでした";
    case VOICEVOX_RESULT_PARSE_KANA_ERROR: return "入力テキストをAquesTalk風記法としてパースすることに失敗しました";
    case VOICEVOX_RESULT_INVALID_AUDIO_QUERY_ERROR: return "無効なaudio_queryです";
    case VOICEVOX_RESULT_INVALID_ACCENT_PHRASE_ERROR: return "無効なaccent_phraseです";
    case VOICEVOX_RESULT_OPEN_ZIP_FILE_ERROR: return "ZIPファイルを開くことに失敗しました";
    case VOICEVOX_RESULT_READ_ZIP_ENTRY_ERROR: return "ZIP内のファイルが読めませんでした";
    case VOICEVOX_RESULT_INVALID_MODEL_HEADER_ERROR: return "モデルの形式が不正です";
    case VOICEVOX_RESULT_MODEL_ALREADY_LOADED_ERROR: return "同じIDのモデルを読むことはできません";
    case VOICEVOX_RESULT_STYLE_ALREADY_LOADED_ERROR: return "同じIDのスタイルを読むことはできません";
    case VOICEVOX_RESULT_INVALID_MODEL_DATA_ERROR: return "モデルデータを読み込めませんでした";
    case VOICEVOX_RESULT_LOAD_USER_DICT_ERROR: return "ユーザー辞書を読み込めませんでした";
    case VOICEVOX_RESULT_SAVE_USER_DICT_ERROR: return "ユーザー辞書を書き込めませんでした";
    case VOICEVOX_RESULT_USER_DICT_WORD_NOT_FOUND_ERROR: return "ユーザー辞書に単語が見つかりませんでした";
    case VOICEVOX_RESULT_USE_USER_DICT_ERROR: return "OpenJTalkのユーザー辞書の設定に失敗しました";
    case VOICEVOX_RESULT_INVALID_USER_DICT_WORD_ERROR: return "ユーザー辞書の単語のバリデーションに失敗しました";
    case VOICEVOX_RESULT_INVALID_UUID_ERROR: return "UUIDの変換に失敗しました";
    case VOICEVOX_RESULT_INVALID_MORA_ERROR: return "無効なmoraです";
    case VOICEVOX_RESULT_INVALID_SCORE_ERROR: return "無効なscoreです";
    case VOICEVOX_RESULT_INVALID_NOTE_ERROR: return "無効なnoteです";
    case VOICEVOX_RESULT_INVALID_FRAME_AUDIO_QUERY_ERROR: return "無効なframe_audio_queryです";
    case VOICEVOX_RESULT_INVALID_FRAME_PHONEME_ERROR: return "無効なframe_phonemeです";
    case VOICEVOX_RESULT_INCOMPATIBLE_QUERIES_ERROR: return "スコアとクエリが互換していません";
    default: return "不明なエラーです";
  }
}

}  // extern "C"
