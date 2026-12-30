<#
.SYNOPSIS
  Track one tadpole per video, optionally followed by the behaviour analysis with the lab
  protocol. A thin wrapper around the app's own commands (`tadpole track`, `tadpole batch`), so
  it follows the same rules as the app:
  - results go to <project>\results\<videos folder name>\ (never into the video folder);
  - a half-finished video is written as .partial.slp, so a crash is never mistaken for a result;
  - -Model auto (default) uses the model chosen for each video's test
    (tracking\runs\recommended_model.txt);
  - two detections per frame are kept: the analysis uses the second only where the first
    sits on a mark;
  - -Analyze uses the lab protocol (video time 1:00-16:00, 138-mm dish), unless -Config is given.

.EXAMPLE
  .\track_videos.ps1 -Videos "D:\tadpole\light-dark videos"            # track every video in the folder
  .\track_videos.ps1 -Videos "D:\tadpole\light-dark" -Analyze           # track + analyse (lab protocol)
  .\track_videos.ps1 -Videos "D:\tadpole\light-dark" -Model tadpole_v3 -Out D:\results\ld -Analyze
#>
param(
    [Parameter(Mandatory)] [string]$Videos,      # a video file or a folder of videos
    [string]$Model = "auto",                     # auto, or a model name (tadpole model list)
    [string]$Out,                                # tracking folder; default <project>\results\<videos folder>\tracking
    [switch]$Analyze,
    [string]$Config,                             # analysis settings YAML; default: the lab protocol
    [double]$DiameterMm = 0                      # only with -Config: the dish's inner diameter
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$pkg = Join-Path $root "tadpole_behavior"
$uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
$env:UV_NO_SYNC = "1"
$item = Get-Item $Videos
$folder = if ($item.PSIsContainer) { $item } else { $item.Directory }
if (-not $Out) { $Out = Join-Path $root "results\$($folder.Name)\tracking" }

$targs = @("run", "--project", $pkg, "tadpole", "track", $item.FullName, "--model", $Model, "-o", $Out)
& $uv @targs
if ($LASTEXITCODE) { throw "tracking failed" }

if ($Analyze) {
    if (-not $Config) {
        $Config = Join-Path (Split-Path $Out -Parent) "lab_protocol.yaml"
        & $uv run --project $pkg tadpole init-config --preset quadrant15 --force $Config | Out-Null
    }
    $aargs = @("run", "--project", $pkg, "tadpole", "batch", $Out, "-o", (Join-Path (Split-Path $Out -Parent) "analysis"),
               "-c", $Config, "--video-dir", $folder.FullName)
    if ($DiameterMm -gt 0) { $aargs += @("--diameter-mm", "$DiameterMm") }
    & $uv @aargs
}
