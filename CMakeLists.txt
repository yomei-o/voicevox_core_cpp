cmake_minimum_required(VERSION 3.16)
project(voicevox_core_cpp CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ONNX (pd.onnx / pi.onnx / d.onnx) の置き場。実行時の既定値になる。
# モデルはライセンス上リポジトリに入れないので、各自で用意する (README 参照)。
set(VV_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/model"
    CACHE PATH "pd.onnx / pi.onnx / d.onnx を置いたディレクトリ")

# 日本語テキスト解析 (OpenJTalk) を組み込むか。
# OFF にすると AquesTalk風記法だけになり、依存は標準ライブラリだけになる。
option(VV_WITH_OPEN_JTALK "OpenJTalk による日本語テキスト解析を有効にする" ON)

# Emscripten では既定でスレッドを使わない (-pthread を付けたときだけ使う)。
if(EMSCRIPTEN AND NOT CMAKE_CXX_FLAGS MATCHES "-pthread")
  set(VV_NO_THREADS_DEFAULT ON)
else()
  set(VV_NO_THREADS_DEFAULT OFF)
endif()
option(VV_NO_THREADS "std::thread を使わない (WASM 用)" ${VV_NO_THREADS_DEFAULT})

# --- ライブラリ本体 ----------------------------------------------------------
set(VV_SOURCES
  src/onnx/model.cpp
  src/onnx/ops.cpp
  src/onnx/runtime.cpp
  src/util/json.cpp
  src/util/zip.cpp
  src/audio_query.cpp
  src/c_api.cpp
  src/kana.cpp
  src/open_jtalk.cpp
  src/synthesizer.cpp
  src/vvm.cpp
)

add_library(voicevox_core_cpp STATIC ${VV_SOURCES})
# インクルードはファイル名だけで書けるように、ディレクトリを全部通す。
target_include_directories(voicevox_core_cpp PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/src/onnx
  ${CMAKE_CURRENT_SOURCE_DIR}/src/util
)

if(NOT VV_NO_THREADS)
  find_package(Threads REQUIRED)
  target_link_libraries(voicevox_core_cpp PUBLIC Threads::Threads)
else()
  target_compile_definitions(voicevox_core_cpp PUBLIC VV_NO_THREADS)
endif()

if(MSVC)
  # ソースが UTF-8 なので /utf-8 は必須。
  # 数値を ONNX Runtime と合わせたいので /fp:fast は使わない。
  target_compile_options(voicevox_core_cpp PUBLIC /utf-8 /W3)
  target_compile_definitions(voicevox_core_cpp PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  target_compile_options(voicevox_core_cpp PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

if(EMSCRIPTEN)
  # Emscripten は既定で例外を投げると abort するので、明示的に有効にする。
  target_compile_options(voicevox_core_cpp PUBLIC -fexceptions)
  target_link_options(voicevox_core_cpp PUBLIC -fexceptions)

  # WebAssembly SIMD。畳み込みの内側ループが 128bit 幅になる。
  option(VV_WASM_SIMD "WebAssembly SIMD (-msimd128) を使う" ON)
  if(VV_WASM_SIMD)
    target_compile_options(voicevox_core_cpp PUBLIC -msimd128)
  endif()
endif()

# --- OpenJTalk ---------------------------------------------------------------
set(VV_OPEN_JTALK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/open_jtalk")
set(VV_DIC_ARCHIVE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/open_jtalk_dic_utf_8-1.11.tar.gz")
set(VV_DIC_DIR "${CMAKE_BINARY_DIR}/open_jtalk_dic_utf_8-1.11")

if(VV_WITH_OPEN_JTALK)
  if(NOT EXISTS "${VV_OPEN_JTALK_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "third_party/open_jtalk がありません。-DVV_WITH_OPEN_JTALK=OFF にするか、"
                        "リポジトリを clone し直してください")
  endif()
  add_subdirectory("${VV_OPEN_JTALK_DIR}" open_jtalk_build EXCLUDE_FROM_ALL)
  target_include_directories(voicevox_core_cpp PRIVATE
    "${VV_OPEN_JTALK_DIR}/jpcommon"
    "${VV_OPEN_JTALK_DIR}/mecab/src"
    "${VV_OPEN_JTALK_DIR}/mecab2njd"
    "${VV_OPEN_JTALK_DIR}/njd"
    "${VV_OPEN_JTALK_DIR}/njd2jpcommon"
    "${VV_OPEN_JTALK_DIR}/njd_set_accent_phrase"
    "${VV_OPEN_JTALK_DIR}/njd_set_accent_type"
    "${VV_OPEN_JTALK_DIR}/njd_set_digit"
    "${VV_OPEN_JTALK_DIR}/njd_set_long_vowel"
    "${VV_OPEN_JTALK_DIR}/njd_set_pronunciation"
    "${VV_OPEN_JTALK_DIR}/njd_set_unvoiced_vowel"
    "${VV_OPEN_JTALK_DIR}/text2mecab"
  )
  target_link_libraries(voicevox_core_cpp PRIVATE openjtalk)
  target_compile_definitions(voicevox_core_cpp PRIVATE VV_WITH_OPEN_JTALK)

  # 辞書は 100MB 近くあるので tar.gz のまま置いてある。初回だけ展開する。
  if(NOT EXISTS "${VV_DIC_DIR}/sys.dic")
    if(NOT EXISTS "${VV_DIC_ARCHIVE}")
      message(FATAL_ERROR "${VV_DIC_ARCHIVE} がありません")
    endif()
    message(STATUS "OpenJTalk の辞書を展開しています (初回のみ、少し時間がかかります)")
    file(ARCHIVE_EXTRACT INPUT "${VV_DIC_ARCHIVE}" DESTINATION "${CMAKE_BINARY_DIR}")
  endif()
  message(STATUS "OpenJTalk 辞書: ${VV_DIC_DIR}")
endif()

# --- 共有ライブラリ (voicevox_core と差し替えられる形) -----------------------
# Emscripten では共有ライブラリの意味が違う (SIDE_MODULE) ので作らない。
if(NOT EMSCRIPTEN)
  add_library(voicevox_core SHARED src/c_api.cpp)
  target_link_libraries(voicevox_core PRIVATE voicevox_core_cpp)
  set_target_properties(voicevox_core PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

# --- 実行ファイル ------------------------------------------------------------
function(vv_add_tool name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE voicevox_core_cpp)
  target_compile_definitions(${name} PRIVATE
    VV_MODEL_DIR="${VV_MODEL_DIR}"
    VV_OPEN_JTALK_DIC_DIR="${VV_DIC_DIR}")
  if(WIN32)
    target_link_libraries(${name} PRIVATE winmm shell32)
  endif()
  if(EMSCRIPTEN)
    # decode だけで 55MB あるのでメモリは伸ばせるようにする。
    # NODERAWFS は node からそのままファイルを読むため (ブラウザでは外すこと)。
    target_link_options(${name} PRIVATE
      -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=4194304 -sNODERAWFS=1 -sEXIT_RUNTIME=1)
  endif()
endfunction()

# 喋らせるサンプル。
vv_add_tool(voicevox src/main.cpp)
# ONNX の中身 (入出力・演算子の種類) を表示する。
vv_add_tool(onnx_info tools/onnx_info.cpp)
# ONNX 3 つを 1 つの .vvm に固める。
vv_add_tool(pack_vvm tools/pack_vvm.cpp)
# 固定入力で 3 モデルを回して結果を .bin に落とす (ONNX Runtime との突き合わせ用)。
vv_add_tool(engine_check tools/engine_check.cpp)
# OpenJTalk の解析結果だけを見る (モデル不要)。
vv_add_tool(analyze_text tools/analyze_text.cpp)

# C API だけを使うサンプル。共有ライブラリ側にリンクする
# (本家のヘッダは Windows で dllimport を張るので、DLL 経由でないと解決できない)。
add_executable(c_api_sample tools/c_api_sample.c)
if(EMSCRIPTEN)
  target_link_libraries(c_api_sample PRIVATE voicevox_core_cpp)
else()
  target_link_libraries(c_api_sample PRIVATE voicevox_core)
endif()
target_include_directories(c_api_sample PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(c_api_sample PRIVATE
  VV_MODEL_DIR="${VV_MODEL_DIR}"
  VV_OPEN_JTALK_DIC_DIR="${VV_DIC_DIR}")
if(MSVC)
  target_compile_options(c_api_sample PRIVATE /utf-8)
endif()
if(NOT EMSCRIPTEN)
  add_custom_command(TARGET c_api_sample POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:voicevox_core> $<TARGET_FILE_DIR:c_api_sample>)
endif()
