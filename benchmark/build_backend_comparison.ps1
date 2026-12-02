param([ValidateSet("Debug", "Release")][string]$Config = "Debug", [switch]$PerfAll)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$buildRoot = Join-Path $root "build-benchmark-cuda"
$outputDir = Join-Path $buildRoot $Config
New-Item -ItemType Directory -Force $outputDir | Out-Null

foreach ($backend in @("cuda", "vulkan")) {
    $dir = Join-Path $buildRoot $backend
    cmake -S $root -B $dir -G Ninja -U CMAKE_PROJECT_ncnn_INCLUDE "-DCMAKE_BUILD_TYPE=$Config" "-DNCNN_CUDA=$($backend -eq 'cuda')" "-DNCNN_VULKAN=$($backend -eq 'vulkan')" -DNCNN_BUILD_BENCHMARK=ON -DNCNN_BUILD_TESTS=ON -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_AVX=OFF
    if ($LASTEXITCODE) { throw "Configure failed ($backend)" }
    $target = if ($PerfAll) { "perf_all" } else { "benchncnn" }
    cmake --build $dir --parallel 5 --target $target test_relu
    if ($LASTEXITCODE) { throw "Build failed ($backend)" }
    ctest --test-dir $dir -R "^test_relu$" --output-on-failure
    if ($LASTEXITCODE) { throw "test_relu failed ($backend)" }
    if ($PerfAll) {
        $name = if ($backend -eq "cuda") { "perf_all.exe" } else { "perf_all_vulkan.exe" }
        Copy-Item "$dir/tests/perf/perf_all.exe" (Join-Path $outputDir $name) -Force
        continue
    }
    $name = if ($backend -eq "cuda") { "benchncnn.exe" } else { "benchncnn_vulkan.exe" }
    Copy-Item "$dir/benchmark/benchncnn.exe" (Join-Path $outputDir $name) -Force
}
