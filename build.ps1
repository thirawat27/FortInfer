<#
.SYNOPSIS
  Build FortInfer with gfortran directly (fallback when fpm is not installed).
.EXAMPLE
  ./build.ps1            # release: static, -O3 -march=native, OpenMP threads
  ./build.ps1 -Debug     # -O0 -g -fcheck=all
  ./build.ps1 -Test      # also build and run test_math
  ./build.ps1 -Ptx       # regenerate src/fortinfer_cuda_ptx.f90 from gpu/kernels.cu
                         # (needs nvcc + MSVC; the generated file is checked in)
  ./build.ps1 -Arch x86-64-v3   # portable -march for release packages (default: native)
  ./build.ps1 -OutDir build/ci  # build somewhere else (e.g. while fortinfer.exe is running)
#>
param(
  [switch]$Debug,
  [switch]$Test,
  [switch]$Ptx,
  [string]$Arch = 'native',
  [string]$OutDir = ''
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$major = [int]((& gfortran -dumpversion).Split('.')[0])
$std = if ($major -ge 14) { '-std=f2023' } else { '-std=f2018' }

if ($Ptx) {
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  $cl = Get-ChildItem "$vs\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe" | Select-Object -Last 1
  New-Item -ItemType Directory -Force build | Out-Null
  # two images: compute_61 (Pascal+, dp4a) and compute_80 (Ampere+, adds int8 tensor cores)
  & nvcc -ccbin $cl.DirectoryName -ptx -arch=compute_61 -O3 -Wno-deprecated-gpu-targets gpu/kernels.cu -o build/kernels.ptx
  if ($LASTEXITCODE -ne 0) { throw 'nvcc failed (compute_61)' }
  & nvcc -ccbin $cl.DirectoryName -ptx -arch=compute_80 -O3 gpu/kernels.cu -o build/kernels_sm80.ptx
  if ($LASTEXITCODE -ne 0) { throw 'nvcc failed (compute_80)' }
  & gfortran $std -O2 tools/embed_ptx.f90 -o build/embed_ptx.exe
  & ./build/embed_ptx.exe src/fortinfer_cuda_ptx.f90 cuda_ptx_source build/kernels.ptx cuda_ptx_sm80 build/kernels_sm80.ptx
  if ($LASTEXITCODE -ne 0) { throw 'embed_ptx failed' }
  Write-Host 'regenerated src/fortinfer_cuda_ptx.f90'
}

$common = @($std, '-fimplicit-none', '-Wall', '-Wno-maybe-uninitialized', '-D_WIN32')
if ($Debug) {
  $flags = $common + @('-O0', '-g', '-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero')
  $out = 'build/debug'
} else {
  $flags = $common + @('-O3', '-ffast-math', '-funroll-loops', '-fopenmp', '-static')
  if ($Arch) { $flags += "-march=$Arch" }
  $out = 'build/release'
}
if ($OutDir) { $out = $OutDir }
New-Item -ItemType Directory -Force $out | Out-Null

$sources = @(
  'src/fortinfer_types.f90',
  'src/fortinfer_os.F90',
  'src/fortinfer_math.f90',
  'src/fortinfer_lora.f90',
  'src/fortinfer_loader.f90',
  'src/fortinfer_tokenizer.f90',
  'src/fortinfer_cuda_ptx.f90',
  'src/fortinfer_cuda.F90',
  'src/fortinfer_transformer.f90',
  'src/fortinfer_sampler.f90',
  'src/fortinfer_capi.f90',
  'src/fortinfer_finetune.f90'
)
$objs = @()
foreach ($s in $sources) {
  $o = Join-Path $out ([IO.Path]::GetFileNameWithoutExtension($s) + '.o')
  $objs += $o
  if ($s -like '*fortinfer_cuda_ptx.f90') {
    # ~1 MB of string literals: no optimisation needed, and only rebuilt when the PTX changed
    $m = Join-Path $out 'fortinfer_cuda_ptx.mod'
    if ((Test-Path $o) -and (Test-Path $m) -and ((Get-Item $o).LastWriteTime -gt (Get-Item $s).LastWriteTime)) { continue }
    & gfortran $std -O0 -ffree-line-length-none -J $out -c $s -o $o
    if ($LASTEXITCODE -ne 0) { throw "compile failed: $s" }
    continue
  }
  & gfortran @flags -J $out -c $s -o $o
  if ($LASTEXITCODE -ne 0) { throw "compile failed: $s" }
}

$exe = Join-Path $out 'fortinfer.exe'
& gfortran @flags -J $out app/main.f90 @objs -lshell32 -o $exe
if ($LASTEXITCODE -ne 0) { throw 'link failed: fortinfer' }
Write-Host "built $exe ($std, gfortran $major)"

if ($Test) {
  $t = Join-Path $out 'test_math.exe'
  & gfortran @flags -J $out test/test_math.f90 @objs -lshell32 -o $t
  if ($LASTEXITCODE -ne 0) { throw 'link failed: test_math' }
  & $t
  if ($LASTEXITCODE -ne 0) { throw 'tests failed' }
}
