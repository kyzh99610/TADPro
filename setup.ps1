<#
Set up TADPro on a new Windows computer (run it again any time: it skips what is there).

    Double-click "Set up this computer.bat", or in PowerShell:
    powershell -ExecutionPolicy Bypass -File setup.ps1 [-Model path\to\my_model.model.zip] [-SkipFfmpeg]

What it does, in order:
  1. uv (the Python installer used by everything here), from astral.sh, if missing
  2. SLEAP 1.6.6 with the exact versions this project was validated with (tracking and training)
  3. the analysis package's environment (tadpole_behavior\.venv)
  4. the trained tracking models: -Model <file>.model.zip, else every file in shared_models\ that is
     not installed yet
  5. the "TADPro.exe" launcher (built with the C# compiler that comes with Windows)
  6. ffmpeg, which joins the camera's video pieces, through winget (part of Windows), if missing
  7. a check of the result ("tadpole doctor")
Needs an internet connection for steps 1, 2, 3 and 6. An NVIDIA GPU is strongly recommended
(training needs it; tracking works without one but is many times slower).
#>
param(
    [string]$Model = "",
    [switch]$InstallFfmpeg,  # (as in earlier versions: now it is installed anyway)
    [switch]$SkipFfmpeg
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$pkg = Join-Path $root "tadpole_behavior"
# the versions the validation was done with
$sleapSpec = @("--python", "3.13", "sleap[nn]==1.6.6", "--with", "sleap-io==0.9.3", "--with", "sleap-nn==0.3.4",
               "--torch-backend", "auto")

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }

# ---- 1. uv
Step "1/7 uv"
$uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
if (-not (Test-Path $uv)) {
    $onPath = Get-Command uv -ErrorAction SilentlyContinue
    if ($onPath) { $uv = $onPath.Source }
}
if (-not (Test-Path $uv)) {
    Write-Host "Installing uv (https://docs.astral.sh/uv/) ..."
    powershell -ExecutionPolicy Bypass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (-not (Test-Path $uv)) { throw "uv did not install. Install it by hand (https://docs.astral.sh/uv/) and run this again." }
}
Write-Host "uv: $uv"
$env:Path = "$(Split-Path $uv);$env:Path"

# ---- 2. SLEAP
Step "2/7 SLEAP 1.6.6 (tracking and training)"
$track = Join-Path $env:USERPROFILE ".local\bin\sleap-track.exe"
if (Test-Path $track) {
    Write-Host "SLEAP is installed: $(Split-Path $track)"
} else {
    Write-Host "Installing SLEAP 1.6.6 with GPU support if this computer has one (several GB, 5-20 min) ..."
    & $uv tool install @sleapSpec
    if ($LASTEXITCODE -ne 0) { throw "SLEAP did not install (see the messages above)." }
}

# ---- 3. analysis environment
Step "3/7 Analysis package (tadpole_behavior)"
& $uv sync --project $pkg
if ($LASTEXITCODE -ne 0) { throw "'uv sync' failed in $pkg (is the app open? close it and run this again)." }
function Tadpole { & $uv run --project $pkg tadpole @args }

# ---- 4. tracking model
Step "4/7 Tracking model"
$have = (Tadpole model list) -join "`n"
if ($Model) {
    Tadpole model import $Model --recommend
} else {
    # Every model file in shared_models\ that is not installed yet: light/dark and green/light each
    # have their own model (tracking\runs\recommended_model.txt says which is used for which test).
    $zips = @(Get-ChildItem (Join-Path $root "shared_models") -Filter *.model.zip -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime)
    $none = $have -match "No trained model"
    foreach ($z in $zips) {
        $name = $z.Name -replace '\.model\.zip$', ''
        if ($have -notmatch "(?m)^\s*$([regex]::Escape($name))\b") {
            if ($none) { Tadpole model import $z.FullName --recommend; $none = $false }
            else { Tadpole model import $z.FullName }
        }
    }
    if ($none) {
        Write-Warning ("No tracking model yet. Put a model file (<name>.model.zip) in shared_models\ and run this again - " +
                       "or train one in the app (tabs 1 and 2).")
    }
    Tadpole model list
}

# ---- 5. launcher
Step "5/7 TADPro.exe"
$exe = Join-Path $root "TADPro.exe"
$source = Join-Path $root "launcher\TADPro.cs"
if ((Test-Path $exe) -and (Get-Item $exe).LastWriteTime -ge (Get-Item $source).LastWriteTime) {
    Write-Host "Launcher present."
} else {
    powershell -ExecutionPolicy Bypass -NoProfile -File (Join-Path $root "launcher\build_launcher.ps1")
    if (-not (Test-Path $exe)) {
        Write-Warning "The launcher could not be built; use 'Start TADPro (with console).bat' instead."
    }
}

# ---- 6. ffmpeg
Step "6/7 ffmpeg (joins the camera's video pieces)"
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    Write-Host "ffmpeg is installed."
} elseif ($SkipFfmpeg) {
    Write-Host "Skipped. Analyzing works without it; joining the camera's video pieces does not."
} elseif (Get-Command winget -ErrorAction SilentlyContinue) {
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -eq 0) { Write-Host "Installed. If TADPro is open, close it and start it again." }
    else { Write-Warning "ffmpeg did not install (see above). Analyzing works without it; joining the camera's video pieces does not." }
    # a program installed just now is found by new windows only: read the path again for the check below
    $env:Path = "$env:Path;" + [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
} else {
    Write-Warning ("ffmpeg is missing, and this Windows has no winget to install it. Analyzing works without it; joining " +
                   "the camera's video pieces does not. Get it from https://www.gyan.dev/ffmpeg/builds/ and add its bin folder to PATH.")
}

# ---- 7. check
Step "7/7 Check"
Tadpole doctor
if ($LASTEXITCODE -eq 0) {
    Write-Host "`nDone. Start the app with 'TADPro.exe' (or the .bat next to it)." -ForegroundColor Green
}
