/*
 * voicevox_core と同じ C API だけを使うサンプル。
 * 本家の voicevox_core.h をそのまま include しているので、
 * リンク先を差し替えるだけで動くことの確認になる。
 *
 *   c_api_sample <VVM か ONNX のディレクトリ> [スタイルID] [出力WAV] [読み]
 *
 * 第 4 引数が漢字かな交じりなら OpenJTalk が要る (辞書は CMake が展開したものを使う)。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include "voicevox_core.h"

static int Fail(const char *where, VoicevoxResultCode code) {
  fprintf(stderr, "%s: %s (%d)\n", where, voicevox_error_result_to_message(code), (int)code);
  return 1;
}

#ifdef _WIN32
/* Windows の argv は ANSI (日本語環境なら CP932) なので、UTF-8 に直して使う。 */
static char **Utf8Args(int *out_argc) {
  int argc = 0;
  LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
  char **argv = (char **)calloc((size_t)argc + 1, sizeof(char *));
  for (int i = 0; i < argc; ++i) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, NULL, 0, NULL, NULL);
    argv[i] = (char *)malloc((size_t)n);
    WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, argv[i], n, NULL, NULL);
  }
  LocalFree(wargv);
  *out_argc = argc;
  return argv;
}
#endif

int main(int argc, char **argv) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  argv = Utf8Args(&argc);
#endif
  const char *model_path = argc > 1 ? argv[1] : VV_MODEL_DIR "/../zundamon.vvm";
  const uint32_t style_id = argc > 2 ? (uint32_t)atoi(argv[2]) : 3;
  const char *wav_path = argc > 3 ? argv[3] : "c_api_sample.wav";
  const char *text = argc > 4 ? argv[4] : "コンニチワ'";

  const VoicevoxOnnxruntime *onnxruntime = NULL;
  VoicevoxResultCode code = voicevox_onnxruntime_load_once(
      voicevox_make_default_load_onnxruntime_options(), &onnxruntime);
  if (code != VOICEVOX_RESULT_OK) return Fail("voicevox_onnxruntime_load_once", code);
  printf("voicevox_core version: %s\n", voicevox_get_version());

  char *devices = NULL;
  if (voicevox_onnxruntime_create_supported_devices_json(onnxruntime, &devices) ==
      VOICEVOX_RESULT_OK) {
    printf("devices: %s\n", devices);
    voicevox_json_free(devices);
  }

  /* OpenJTalk の辞書。無くても AquesTalk風記法なら動く。 */
  OpenJtalkRc *open_jtalk = NULL;
  code = voicevox_open_jtalk_rc_new(VV_OPEN_JTALK_DIC_DIR, &open_jtalk);
  if (code != VOICEVOX_RESULT_OK) {
    fprintf(stderr, "[警告] OpenJTalk の辞書を読めませんでした。カナ入力のみになります\n");
    open_jtalk = NULL;
  }

  VoicevoxSynthesizer *synthesizer = NULL;
  code = voicevox_synthesizer_new(onnxruntime, open_jtalk,
                                  voicevox_make_default_initialize_options(), &synthesizer);
  if (code != VOICEVOX_RESULT_OK) return Fail("voicevox_synthesizer_new", code);

  VoicevoxVoiceModelFile *model = NULL;
  code = voicevox_voice_model_file_open(model_path, &model);
  if (code != VOICEVOX_RESULT_OK) return Fail("voicevox_voice_model_file_open", code);

  uint8_t id[16];
  voicevox_voice_model_file_id(model, &id);
  printf("model id: ");
  for (int k = 0; k < 16; ++k) printf("%02x", id[k]);
  printf("\n");

  code = voicevox_synthesizer_load_voice_model(synthesizer, model);
  if (code != VOICEVOX_RESULT_OK) return Fail("voicevox_synthesizer_load_voice_model", code);
  voicevox_voice_model_file_delete(model);

  char *metas = voicevox_synthesizer_create_metas_json(synthesizer);
  printf("metas: %.200s\n", metas);
  voicevox_json_free(metas);

  /* まず AudioQuery を作って中身を見せてから合成する。 */
  char *query = NULL;
  const int looks_like_kana = (strchr(text, '\'') != NULL);
  code = looks_like_kana
             ? voicevox_synthesizer_create_audio_query_from_kana(synthesizer, text, style_id, &query)
             : voicevox_synthesizer_create_audio_query(synthesizer, text, style_id, &query);
  if (code != VOICEVOX_RESULT_OK) return Fail("create_audio_query", code);
  printf("audio query: %.300s%s\n", query, strlen(query) > 300 ? " ..." : "");

  uintptr_t wav_length = 0;
  uint8_t *wav = NULL;
  VoicevoxSynthesisOptions options = voicevox_make_default_synthesis_options();
  options.enable_interrogative_upspeak = true;
  code = voicevox_synthesizer_synthesis(synthesizer, query, style_id, options, &wav_length, &wav);
  voicevox_json_free(query);
  if (code != VOICEVOX_RESULT_OK) return Fail("voicevox_synthesizer_synthesis", code);

  FILE *out = fopen(wav_path, "wb");
  if (!out) {
    fprintf(stderr, "%s に書き込めません\n", wav_path);
    return 1;
  }
  fwrite(wav, 1, wav_length, out);
  fclose(out);
  printf("保存しました: %s (%zu バイト)\n", wav_path, (size_t)wav_length);

  voicevox_wav_free(wav);
  voicevox_synthesizer_delete(synthesizer);
  if (open_jtalk) voicevox_open_jtalk_rc_delete(open_jtalk);
  return 0;
}
