<#
.SYNOPSIS
  Track a LIST of videos (from different folders) with a trained top-down model, one tadpole
  per video. Already-tracked videos are skipped, so the run can be stopped and restarted.

.DESCRIPTION
  -List is a text file with one full video path per line, or a CSV with a "video" column.
  Predictions go to <Out>\<video name>.predictions.slp; a log with the time per video is
  appended to <Out>\tracking_log.csv.
  Tracking uses fast_track.py (same models and points as sleap-track, about 4x faster: frame
  resizing on the GPU, no wasted padding). -Plain uses the standard sleap-track instead.
  A video that is missing or fails is logged and the rest are still tracked; at the end the number
  of failed videos is printed and the script exits with code 1 (0 when every video is tracked).
  -MaxInstances: detections kept per frame (default 2, as in the app). There is one tadpole
  per video: the stronger detection is the track (what -n 1 keeps); the second is used only where the first
  sits on a mark and the second lies away from it (lookalike.py).

.EXAMPLE
  .\track_list.ps1 -List C:\my_videos\trials.csv -Model my_model -Out C:\my_videos\predictions
#>
param(
    [Parameter(Mandatory)] [string]$List,
    [Parameter(Mandatory)] [string]$Model,
    [Parameter(Mandatory)] [string]$Out,
    [switch]$Plain,
    [int]$MaxInstances = 2
)
$ErrorActionPreference = "Stop"
if ($Plain) {
    $track = Join-Path $env:USERPROFILE ".local\bin\sleap-track.exe"; $pre = @()
} else {
    $track = Join-Path $env:APPDATA "uv\tools\sleap\Scripts\python.exe"; $pre = @(Join-Path $PSScriptRoot "fast_track.py")
}
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$centroid = Join-Path $root "runs\${Model}_centroid"
$instance = Join-Path $root "runs\${Model}_centered_instance"
# a finished model: both folders with a checkpoint (some old model folders keep only their settings)
foreach ($m in $centroid, $instance) { if (-not (Test-Path (Join-Path $m "best.ckpt"))) { throw "Model not installed (no best.ckpt): $m" } }

$videos = @(@(if ($List -match '\.csv$') { (Import-Csv $List).video } else { Get-Content $List }) |
    Where-Object { $_ -and $_.Trim() } | ForEach-Object { $_.Trim() })
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out "tracking_log.csv"
function Add-LogLine([string]$line, [switch]$New) {
    # two lists tracked side by side into one folder share this log: retry while the other one is writing
    # (one lane stopped at its start because both created the log at the same moment)
    for ($try = 1; ; $try++) {
        try {
            if ($New) { if (-not (Test-Path $log)) { $line | Out-File $log -Encoding utf8 -ErrorAction Stop } }
            else { $line | Out-File $log -Append -Encoding utf8 -ErrorAction Stop }
            return
        } catch {
            if ($try -ge 20) { Write-Warning "could not write to $log ($_): $line"; return }
            Start-Sleep -Milliseconds (200 * $try)
        }
    }
}
Add-LogLine "video,seconds,status" -New
$i = 0
$failed = @()
foreach ($v in $videos) {
    $i++
    if (-not (Test-Path -LiteralPath $v -PathType Leaf)) {  # e.g. the drive is not connected: try the rest
        Write-Warning "[$i/$($videos.Count)] video not found: $v"
        Add-LogLine "$(Split-Path $v -Leaf),0,MISSING"
        $failed += (Split-Path $v -Leaf)
        continue
    }
    $f = Get-Item -LiteralPath $v
    $pred = Join-Path $Out "$($f.BaseName).predictions.slp"
    if (Test-Path $pred) { Write-Host "[$i/$($videos.Count)] skip (exists): $($f.Name)"; continue }
    Write-Host "[$i/$($videos.Count)] Tracking $($f.FullName)" -ForegroundColor Cyan
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $part = Join-Path $Out "$($f.BaseName).partial.slp"
    & $track @pre $f.FullName -m $centroid -m $instance -n $MaxInstances -o $part
    $ok = ($LASTEXITCODE -eq 0) -and (Test-Path $part)
    if ($ok) { Move-Item $part $pred -Force }  # only complete files get the final name
    Add-LogLine "$($f.Name),$([int]$sw.Elapsed.TotalSeconds),$(if ($ok) { 'ok' } else { 'FAILED' })"
    if (-not $ok) { Write-Warning "tracking failed: $($f.Name)"; $failed += $f.Name }
}
if ($failed.Count) {
    Write-Host ("$($failed.Count) of $($videos.Count) video(s) FAILED (not tracked; see $log): " +
                ($failed -join ", ")) -ForegroundColor Red
    exit 1
}
Write-Host "Done: $Out" -ForegroundColor Green
exit 0
