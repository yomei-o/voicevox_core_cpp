# Emscripten (WASM) でビルドする。
#
#   .\build_wasm.ps1 [-Emsdk C:\path\to\emsdk] [-OpenJtalk]
#
# emsdk_env.bat は対話シェルを開いてしまうことがあるので呼ばず、
# ツールチェインファイルを直接指定する。
param(
  [string]$Emsdk = "C:\prog\emsdk\emsdk",
  [switch]$OpenJtalk
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

$emscripten = Join-Path $Emsdk "upstream\emscripten"
$toolchain = Join-Path $emscripten "cmake\Modules\Platform\Emscripten.cmake"
if (-not (Test-Path $toolchain)) { throw "emsdk が見つかりません: $Emsdk" }

# emcc と node にパスを通す。
$node = Get-ChildItem (Join-Path $Emsdk "node") -Directory | Select-Object -First 1
$env:EM_CONFIG = Join-Path $Emsdk ".emscripten"
$env:PATH = "$emscripten;$($node.FullName)\bin;$env:PATH"

# ninja が無ければ Visual Studio に同梱のものを使う。
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
  $ninja = Get-ChildItem "C:\Program Files\Microsoft Visual Studio" -Recurse -Filter ninja.exe `
           -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($ninja) { $env:PATH = "$($ninja.Directory.FullName);$env:PATH" }
}

# OpenJTalk は辞書が 100MB 近くあり WASM では扱いにくいので、既定では外す。
$jtalk = if ($OpenJtalk) { "ON" } else { "OFF" }

cmake -S $root -B "$root/build_wasm" -G Ninja `
      -DCMAKE_BUILD_TYPE=Release `
      -DCMAKE_TOOLCHAIN_FILE="$toolchain" `
      -DVV_WITH_OPEN_JTALK=$jtalk
cmake --build "$root/build_wasm"

Write-Host ""
Write-Host "voicevox.js / voicevox.wasm : $root\build_wasm" -ForegroundColor Green
Write-Host "node で動かす例:" -ForegroundColor Green
Write-Host "  node build_wasm\voicevox.js `"ズンダモ'ンナノダ`" 3 out.wav model"
