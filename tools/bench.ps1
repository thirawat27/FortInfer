<#
.SYNOPSIS
  Benchmark FortInfer on CPU and GPU for a set of GGUF models, and check that the
  greedy output is the same on both backends.
.EXAMPLE
  ./tools/bench.ps1 -Models D:\models\*.gguf -Prompt prompt.txt
  ./tools/bench.ps1 -Models a.gguf,b.gguf -Exe build/release/fortinfer.exe -NPredict 64
.NOTES
  Prints one Markdown row per model:
  | model | CPU prompt | CPU decode | GPU prompt | GPU decode | CPU = GPU output |
  All speeds are tok/s as reported on stderr ([prompt] / [decode]).
#>
param(
  [Parameter(Mandatory)] [string[]]$Models,
  [Parameter(Mandatory)] [string]$Prompt,
  [string]$Exe = "$PSScriptRoot/../build/release/fortinfer.exe",
  [int]$NPredict = 64,
  [int]$Ctx = 1024
)
$ErrorActionPreference = 'Stop'
$tmp = New-Item -ItemType Directory -Force (Join-Path ([IO.Path]::GetTempPath()) "fi-bench-$PID")

function Invoke-Run([string]$model, [string[]]$extra) {
  $errf = Join-Path $tmp 'err.txt'
  $out = & $Exe -m $model -f $Prompt -n $NPredict -t 0 -c $Ctx @extra 2> $errf
  $err = Get-Content $errf -Raw
  $p = if ($err -match '\[prompt\][^,]*,\s*([\d.]+) tok/s') { [double]$Matches[1] } else { [double]::NaN }
  $d = if ($err -match '\[decode\][^,]*,\s*([\d.]+) tok/s') { [double]$Matches[1] } else { [double]::NaN }
  [pscustomobject]@{ Prompt = $p; Decode = $d; Text = ($out -join "`n") }
}

'| model | CPU prompt | CPU decode | GPU prompt | GPU decode | CPU = GPU output |'
'|---|---|---|---|---|---|'
foreach ($m in ($Models | ForEach-Object { Get-Item $_ } | Sort-Object Name)) {
  $cpu = Invoke-Run $m.FullName @('-ngl', '0')
  $gpu = Invoke-Run $m.FullName @('-ngl', '-1')
  $same = if ($cpu.Text -ceq $gpu.Text) { 'yes' } else { 'no' }
  '| {0} | {1:N0} | {2:N1} | {3:N0} | {4:N1} | {5} |' -f $m.BaseName, $cpu.Prompt, $cpu.Decode, $gpu.Prompt, $gpu.Decode, $same
}
Remove-Item -Recurse -Force $tmp
