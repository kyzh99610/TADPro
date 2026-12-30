<#
.SYNOPSIS
  Train a SLEAP 1.6 top-down model (centroid + centered-instance) for single-tadpole tracking.

.DESCRIPTION
  1. sleap-nn auto-config sizes crops / input scale from your labels.
  2. tune_config.py applies the single-tadpole settings (full-rotation and brightness/contrast
     augmentation, grayscale, gut anchor, hard-keypoint mining, RAM caching, patience).
  3. Trains the centroid model, then the centered-instance model, on the GPU.
  Models go to tracking\runs\<Name>_centroid and tracking\runs\<Name>_centered_instance;
  the exact configs used are kept in tracking\configs\<Name>\.

  -InitFrom <model> starts from an earlier model's weights instead of random ones (fine-tuning,
  usually 2-3x faster; see tune_config.py).

.EXAMPLE
  .\train_topdown.ps1 -Labels ...\labels\train_tadpole_v5.slp -Name tadpole_v5 -InitFrom tadpole_v4
  .\train_topdown.ps1 -Labels ...\labels\my_project.v001.slp -Name mymodel_v1      # from scratch
#>
param(
    [Parameter(Mandatory)] [string]$Labels,
    [string]$Name = "tadpole",
    [int]$MaxEpochs = 200,
    [string]$InitFrom,       # earlier model to start from (name in tracking\runs)
    [switch]$NoTune          # train with sleap-nn's plain auto-config instead
)
$ErrorActionPreference = "Stop"
$tool = Join-Path $env:APPDATA "uv\tools\sleap\Scripts"
$sleapnn = Join-Path $tool "sleap-nn.exe"
$python = Join-Path $tool "python.exe"
if (-not (Test-Path $sleapnn)) { throw "sleap-nn not found at $sleapnn (see docs\ENVIRONMENT.md)" }
$Labels = (Resolve-Path $Labels).Path
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path   # ...\tracking
$cfgDir = Join-Path $root "configs\$Name"
New-Item -ItemType Directory -Force $cfgDir, (Join-Path $root "runs") | Out-Null

if ($InitFrom -and $NoTune) { throw "-InitFrom needs the tuned settings; leave out -NoTune" }
& $sleapnn config $Labels --auto --pipeline topdown -o (Join-Path $cfgDir "$Name.yaml")
if ($LASTEXITCODE) { throw "config generation failed" }
if (-not $NoTune) {
    $targs = @("-I", (Join-Path $PSScriptRoot "tune_config.py"), (Join-Path $cfgDir $Name))
    if ($InitFrom) { $targs += @("--init-from", (Join-Path $root "runs\$InitFrom")) }
    & $python @targs
    if ($LASTEXITCODE) { throw "config tuning failed" }
}

Push-Location $root   # relative ckpt_dir avoids Hydra quoting issues with spaces in paths
try {
    foreach ($kind in "centroid", "centered_instance") {
        $cfg = Join-Path $cfgDir "${Name}_$kind.yaml"
        Write-Host "=== Training $kind -> runs\${Name}_$kind" -ForegroundColor Cyan
        & $sleapnn train $cfg `
            "trainer_config.ckpt_dir=runs" `
            "trainer_config.run_name=${Name}_$kind" `
            "trainer_config.max_epochs=$MaxEpochs"
        if ($LASTEXITCODE) { throw "training $kind failed" }
    }
} finally { Pop-Location }
Write-Host "Done. Models: $root\runs\${Name}_centroid and $root\runs\${Name}_centered_instance" -ForegroundColor Green
Write-Host "Check accuracy: & '$sleapnn' info runs\${Name}_centered_instance" -ForegroundColor Green
