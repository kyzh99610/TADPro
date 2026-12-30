<#
.SYNOPSIS
  Rebuild "TADPro.exe" (the double-click launcher) in the project folder.
  Uses the C# compiler that ships with Windows (.NET Framework 4) - nothing to install.
#>
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$root = (Resolve-Path (Join-Path $here "..")).Path
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $csc)) { throw "C# compiler not found at $csc" }
$uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
& $uv run --project (Join-Path $root "tadpole_behavior") python (Join-Path $here "make_icon.py") (Join-Path $here "tadpole.ico")
$exe = Join-Path $root "TADPro.exe"
& $csc /nologo /target:winexe /optimize+ /r:System.Windows.Forms.dll "/win32icon:$(Join-Path $here 'tadpole.ico')" "/out:$exe" (Join-Path $here "TADPro.cs")
if ($LASTEXITCODE) { throw "compile failed" }
Write-Host "Built $exe"
