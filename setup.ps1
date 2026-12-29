<#
U1 Scan Studio setup: a private Python 3.10 environment in .venv (uv, no system Python needed), the packages,
optionally the model-building packages (NVIDIA graphics card; or a recent AMD Radeon, in a Python 3.12
environment .venv_recon), and a Start menu / desktop shortcut.
  powershell -ExecutionPolicy Bypass -File setup.ps1 [-Gpu auto|yes|no] [-NoShortcut]
Run again any time: it only adds what is missing.
#>
param([ValidateSet("auto", "yes", "no")][string]$Gpu = "auto", [switch]$NoShortcut)
# Windows PowerShell 5.1 turns a native program's stderr (uv's progress lines) into errors: "Stop" would abort on
# them, so cmdlets get -ErrorAction Stop and native programs are checked by exit code
$ErrorActionPreference = "Continue"
$AppDir = $PSScriptRoot
Set-Location $AppDir
New-Item -ItemType Directory -Force (Join-Path $AppDir ".tools") | Out-Null
Start-Transcript -Path (Join-Path $AppDir ".tools\setup.log") -Append | Out-Null
trap { Write-Host "Setup failed: $_" -ForegroundColor Red; Write-Host "Log: $AppDir\.tools\setup.log"; Stop-Transcript | Out-Null; exit 1 }
function Step($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Yellow }

# 1. uv (a small Python installer, kept inside the app folder)
$UvDir = Join-Path $AppDir ".tools\uv"; $Uv = Join-Path $UvDir "uv.exe"
if (-not (Test-Path $Uv)) {
    Step "Downloading uv"
    New-Item -ItemType Directory -Force $UvDir -ErrorAction Stop | Out-Null
    $zip = Join-Path $env:TEMP "uv-x86_64-pc-windows-msvc.zip"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = "SilentlyContinue"   # PowerShell 5.1's progress bar makes the download very slow
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip -UseBasicParsing -ErrorAction Stop
    Expand-Archive $zip -DestinationPath $UvDir -Force -ErrorAction Stop; Remove-Item $zip
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $AppDir ".tools\python"
$env:UV_CACHE_DIR = Join-Path $AppDir ".tools\cache"

# 2. Python 3.10 + packages
$Py = Join-Path $AppDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Step "Python 3.10"; & $Uv venv .venv --python cpython-3.10-windows-x86_64 --managed-python; if ($LASTEXITCODE) { throw "uv venv failed" } }
Step "Packages"
& $Uv pip install --python $Py -r requirements.txt -r requirements-cloud.txt; if ($LASTEXITCODE) { throw "package install failed" }

# 3. model building: an NVIDIA graphics card (CUDA), or a recent AMD Radeon (2026-12-25)
$hasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
# AMD: AMD's PyTorch for Windows (ROCm 7.2.1) runs on Python 3.12 only, so it gets its own environment, .venv_recon (the
# build steps use it when it exists: tools/process_scan.py, app/server.py recon_python); the app itself stays on 3.10.
# The chips its PyTorch is built for (torch._C._cuda_getArchFlags, 2026-12-25): gfx1100-1102 (RX 7000 series, PRO W7000),
# gfx1200/1201 (RX 9000 series, AI PRO R9000), gfx1150/1151 (Radeon 880M/890M, 8040S-8060S built into Ryzen AI processors).
# Not older Radeon cards or the other built-in Radeon graphics (780M and similar).
$amd = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name } | Where-Object { $_ -match "Radeon" })
if ($env:U1_SETUP_FAKE_AMD) { $hasNvidia = $false; $amd = @($env:U1_SETUP_FAKE_AMD) }   # tests: an AMD card on a PC without one
$amdOk = @($amd | Where-Object { $_ -match "RX\s*[79]\d{3}|PRO W7\d{3}|AI PRO R9\d{3}|\b8[89]0M\b|\b80[4-6]0S\b" })
# Windows 10 too (2026-12-26): AMD's docs name Windows 11 only, but a user builds models with AMD's PyTorch on an
# RX 7900 XTX under Windows 10. Its own check still tells (AMD GPU: True/False, below).
$RDir = Join-Path $AppDir ".venv_recon"; $RPy = Join-Path $RDir "Scripts\python.exe"; $RMark = Join-Path $RDir "u1_amd.txt"
$choice = Join-Path $AppDir ".tools\gpu_choice.txt"   # written by the installer (its "Build 3D models on this PC" box)
if ($Gpu -eq "auto" -and (Test-Path $choice)) { $Gpu = (Get-Content $choice -Raw).Trim() }
if ($Gpu -eq "auto") { $Gpu = $(if ($hasNvidia -or $amdOk.Count) { "yes" } else { "no" }) }
if ($Gpu -eq "yes" -and -not $hasNvidia) {
    $why = $null
    if (-not $amd.Count) { $why = "No NVIDIA driver (nvidia-smi) or AMD Radeon card found" }
    elseif (-not $amdOk.Count) { $why = "AMD's PyTorch for Windows does not support this card ($($amd -join ', ')); it needs an RX 7000 or RX 9000 series card (or the Radeon 880M/890M/8040S-8060S of a Ryzen AI processor)" }
    if ($why) { Write-Host "$($why): skipping model building. Scans can be exported and built on another PC." -ForegroundColor DarkYellow; $Gpu = "no" }
}
if ($Gpu -eq "yes" -and $hasNvidia) {
    # an earlier AMD card's environment would take over the builds
    if (Test-Path $RMark) { Remove-Item -Recurse -Force $RDir -ErrorAction Stop }
    # 2026-12-27 (GitHub issue #8, RTX 5090): the CUDA 12.6 build of PyTorch has kernels up to compute capability 9.0;
    # RTX 50 series cards (12.0) and other Blackwell cards (10.x) need the CUDA 13.0 build, which needs driver 580 or newer
    # and no longer runs on the oldest cards (GTX 900/1000), so each PC gets the build its card needs
    $nv = @(& nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>$null | Where-Object { $_ -match "," })
    if ($env:U1_SETUP_FAKE_NVIDIA) { $nv = @($env:U1_SETUP_FAKE_NVIDIA) }   # tests: "NVIDIA GeForce RTX 5090, 12.0, 576.02"
    $new = @($nv | Where-Object { $_ -match ",\s*(\d+)\.\d+\s*," -and [int]$Matches[1] -ge 10 })
    $req = "requirements-gpu.txt"; $cuda = "CUDA"
    if ($new.Count) {
        $req = Join-Path $AppDir ".tools\requirements-gpu-cu130.txt"; $cuda = "CUDA 13.0"
        (Get-Content requirements-gpu.txt) -replace "cu126", "cu130" | Set-Content -Path $req -Encoding ascii
        $drv = ($new[0] -split ",")[-1].Trim()
        if ($drv -match "^(\d+)" -and [int]$Matches[1] -lt 580) { Write-Host "$(($new[0] -split ',')[0].Trim()) needs NVIDIA driver 580 or newer (this PC has $drv): update the graphics driver (nvidia.com/drivers or the NVIDIA app), then run Start menu > U1 Scan Studio > Repair or add model building." -ForegroundColor DarkYellow }
    }
    Step "Model building (PyTorch with $cuda, about 3 GB)"
    & $Uv pip install --python $Py --index-strategy unsafe-best-match -r $req; if ($LASTEXITCODE) { throw "GPU package install failed" }
    # a small calculation on the card: "CUDA: True" alone does not mean this PyTorch has kernels for it
    & $Py -c "import torch; ok = torch.cuda.is_available(); print('CUDA:', ok, torch.cuda.get_device_name(0) if ok else ''); ok and print('GPU test:', int((torch.ones(4, device='cuda') * 2).sum()) == 8)"
} elseif ($Gpu -eq "yes") {
    Step "Model building for the AMD card $($amdOk[0]) (Python 3.12 + AMD's PyTorch, about 2.5 GB)"
    if ((Test-Path $RPy) -and ((& $RPy -c "import sys; print(sys.version_info[:2] == (3, 12))") -ne "True")) { Remove-Item -Recurse -Force $RDir -ErrorAction Stop }
    if (-not (Test-Path $RPy)) { & $Uv venv .venv_recon --python cpython-3.12-windows-x86_64 --managed-python; if ($LASTEXITCODE) { throw "uv venv failed" } }
    Set-Content -Path $RMark -Value "AMD: setup.ps1 made this environment for $($amdOk[0])" -Encoding ascii
    & $Uv pip install --python $RPy -r requirements.txt -r requirements-gpu-amd.txt; if ($LASTEXITCODE) { throw "GPU package install failed" }
    $seen = & $RPy -c "import torch; ok = torch.cuda.is_available(); print('AMD GPU:', ok, torch.cuda.get_device_name(0) if ok else '')"
    $seen = ($seen | Out-String).Trim(); Write-Host $seen
    if ($seen -notmatch "AMD GPU: True") { Write-Host "AMD's PyTorch does not see the card. Update the AMD graphics driver (AMD Software: Adrenalin Edition 26.2.2 or newer), restart the PC, then run Start menu > U1 Scan Studio > Repair or add model building." -ForegroundColor DarkYellow }
} else { Write-Host "Model building not installed: this PC scans; export scans to build them on a PC with an NVIDIA card (or a recent AMD Radeon), or build in the cloud (Build on > Cloud)." }

# 4. shortcuts
if (-not $NoShortcut) {
    Step "Shortcuts"
    $ws = New-Object -ComObject WScript.Shell
    foreach ($dir in @([Environment]::GetFolderPath("Programs"), [Environment]::GetFolderPath("Desktop"))) {
        $s = $ws.CreateShortcut((Join-Path $dir "U1 Scan Studio.lnk"))
        $s.TargetPath = Join-Path $AppDir ".venv\Scripts\pythonw.exe"; $s.Arguments = "`"$AppDir\app\desktop.py`""
        $s.WorkingDirectory = $AppDir; $s.IconLocation = "$AppDir\app\icon.ico"; $s.Save()
    }
}
Remove-Item (Join-Path $AppDir ".tools\setup_pending") -ErrorAction SilentlyContinue
Step "Done. Start U1 Scan Studio from the Start menu or the desktop."
Stop-Transcript | Out-Null
