# VS2022 + CMake でビルドする。
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

cmake -S $root -B "$root/build" -G "Visual Studio 17 2022" -A x64
cmake --build "$root/build" --config Release

$out = "$root\build\Release"
Write-Host ""
Write-Host "voicevox  : $out\voicevox.exe   (喋らせるサンプル)" -ForegroundColor Green
Write-Host "onnx_info : $out\onnx_info.exe  (ONNX の中身を表示)"
Write-Host "pack_vvm  : $out\pack_vvm.exe   (ONNX 3 つを .vvm に固める)"
