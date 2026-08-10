cmake_minimum_required(VERSION 3.16)
project(voicevox_core_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ONNX (pd.onnx / pi.onnx / d.onnx) の置き場。実行時の既定値になる。
# モデルはライセンス上リポジトリに入れないので、各自で用意する (README 参照)。
set(VV_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/model"
    CACHE PATH "pd.onnx / pi.onnx / d.onnx を置いたディレクトリ")

find_package(Threads REQUIRED)

# --- ライブラリ本体 ----------------------------------------------------------
# 外部依存は無し。ONNX の読み込みも推論も zip も JSON も全部ここに入っている。
add_library(voicevox_core_cpp STATIC
  src/onnx/model.cpp
  src/onnx/ops.cpp
  src/onnx/runtime.cpp
  src/util/json.cpp
  src/util/zip.cpp
  src/kana.cpp
  src/synthesizer.cpp
  src/vvm.cpp
)
target_include_directories(voicevox_core_cpp PUBLIC src)
target_link_libraries(voicevox_core_cpp PUBLIC Threads::Threads)

if(MSVC)
  # ソースが UTF-8 なので /utf-8 は必須。
  # 数値を ONNX Runtime と合わせたいので /fp:fast は使わない。
  target_compile_options(voicevox_core_cpp PUBLIC /utf-8 /W3)
  target_compile_definitions(voicevox_core_cpp PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  target_compile_options(voicevox_core_cpp PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

# --- 実行ファイル ------------------------------------------------------------
function(vv_add_tool name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE voicevox_core_cpp)
  target_compile_definitions(${name} PRIVATE VV_MODEL_DIR="${VV_MODEL_DIR}")
  if(WIN32)
    target_link_libraries(${name} PRIVATE winmm shell32)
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
