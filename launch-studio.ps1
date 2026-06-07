# ==============================================================
# launch-studio.ps1 - One-click launcher for Wheel Studio
# ==============================================================
# Place in the AI_WHEEL_GEN folder. Run via launch-studio.bat
# (which bypasses execution policy for you).
#
# What it does:
#   1. Verifies Node.js + server.js are present
#   2. Launches ComfyUI in a separate window if its folder is here
#   3. Opens wheel-studio.html in your default browser
#   4. Runs node server.js in the foreground (logs visible here)
# ==============================================================

$ErrorActionPreference = "Continue"

# Make any unhandled exceptions visible instead of silently closing
trap {
    Write-Host ""
    Write-Host "  [FATAL] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "  Line: $($_.InvocationInfo.ScriptLineNumber)" -ForegroundColor DarkGray
    Read-Host "Press Enter to exit"
    exit 1
}

# Pin working dir to the script's location
$ScriptDir = $PSScriptRoot
if (-not $ScriptDir) { $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $ScriptDir

Write-Host ""
Write-Host "  =============================================" -ForegroundColor Red
Write-Host "        W H E E L   S T U D I O" -ForegroundColor Red
Write-Host "  =============================================" -ForegroundColor Red
Write-Host "  Working dir: $ScriptDir" -ForegroundColor DarkGray
Write-Host ""

# --- Prerequisite checks ---
$failed = $false

# Node.js
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCmd) {
    Write-Host "  [X] Node.js not in PATH" -ForegroundColor Red
    Write-Host "      Install from https://nodejs.org/" -ForegroundColor DarkGray
    $failed = $true
}
else {
    $nodeVer = (node --version 2>$null)
    Write-Host "  [OK] Node.js $nodeVer" -ForegroundColor Green
}

# server.js
if (Test-Path "server.js") {
    Write-Host "  [OK] server.js found" -ForegroundColor Green
}
else {
    Write-Host "  [X] server.js not in $ScriptDir" -ForegroundColor Red
    $failed = $true
}

# Python venv (used by smart compositor + wheel detector)
$PythonExe = "C:\Users\Hrinca\Downloads\kohya_ss-master\venv\Scripts\python.exe"
if (Test-Path $PythonExe) {
    Write-Host "  [OK] Python venv reachable" -ForegroundColor Green
}
else {
    Write-Host "  [!] Python venv not at expected path:" -ForegroundColor Yellow
    Write-Host "      $PythonExe" -ForegroundColor DarkGray
    Write-Host "      Edit PYTHON_EXE in server.js if your venv lives elsewhere." -ForegroundColor DarkGray
}

# Look for ComfyUI inside the project folder (optional)
$ComfyUIBat = $null
$ComfyUICandidates = @(
    "ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\run_nvidia_gpu.bat",
    "ComfyUI_windows_portable\run_nvidia_gpu.bat",
    "ComfyUI\run_nvidia_gpu.bat"
)
foreach ($candidate in $ComfyUICandidates) {
    if (Test-Path $candidate) {
        $ComfyUIBat = $candidate
        break
    }
}
if ($ComfyUIBat) {
    Write-Host "  [OK] ComfyUI found: $ComfyUIBat" -ForegroundColor Green
}
else {
    Write-Host "  [ ] ComfyUI not in folder (skipping - smart compositor still works)" -ForegroundColor DarkGray
}

if ($failed) {
    Write-Host ""
    Write-Host "  Fix the [X] issues above and re-run." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# --- Kill orphans on the ports we need ---
# ComfyUI close button often only closes the window; the python.exe lingers
# and still holds port 8188 + the SQLite DB. Same can happen with node on
# 3001 after a crash. Reap them here before launching.
function StopOrphanOnPort {
    param([int]$Port, [string]$Label)
    $conn = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue |
            Select-Object -First 1
    if (-not $conn) { return $false }
    $orphanPid = $conn.OwningProcess
    $proc = Get-Process -Id $orphanPid -ErrorAction SilentlyContinue
    if (-not $proc) { return $false }
    Write-Host "  [!] Reaping orphan $Label (PID $orphanPid, $($proc.ProcessName)) on port $Port" -ForegroundColor Yellow
    try { Stop-Process -Id $orphanPid -Force -ErrorAction Stop } catch {}
    Start-Sleep -Milliseconds 600
    return $true
}

$killedAny = $false
$killedAny = (StopOrphanOnPort -Port 8188 -Label "ComfyUI") -or $killedAny
$killedAny = (StopOrphanOnPort -Port 3001 -Label "node server") -or $killedAny
if ($killedAny) {
    Write-Host "  Cleaned up - ports 8188 / 3001 are free now." -ForegroundColor DarkGray
}

# --- Launch ComfyUI in a new window if available ---
if ($ComfyUIBat) {
    Write-Host ""
    Write-Host "  Launching ComfyUI in a new window..." -ForegroundColor Cyan
    $abs = (Resolve-Path $ComfyUIBat).Path
    $cwd = Split-Path $abs
    Start-Process -FilePath $abs -WorkingDirectory $cwd
    Start-Sleep -Seconds 1
}

# --- Schedule the studio page to open in the browser after a short delay ---
$studio = Join-Path $ScriptDir "wheel-studio.html"
if (Test-Path $studio) {
    Start-Job -ScriptBlock {
        param($path)
        Start-Sleep -Seconds 3
        Start-Process $path
    } -ArgumentList $studio | Out-Null
    Write-Host "  Browser will open wheel-studio.html in 3 seconds..." -ForegroundColor DarkGray
}

# --- Run server.js in the foreground ---
Write-Host ""
Write-Host "  =============================================" -ForegroundColor Cyan
Write-Host "  Wheel Studio server: http://localhost:3001" -ForegroundColor Cyan
Write-Host "  Press Ctrl+C to stop the server" -ForegroundColor DarkGray
Write-Host "  =============================================" -ForegroundColor Cyan
Write-Host ""

node server.js

# --- Cleanup ---
Write-Host ""
Write-Host "  Server stopped." -ForegroundColor Yellow
Write-Host "  (ComfyUI runs in its own window - close it manually if needed.)" -ForegroundColor DarkGray
Read-Host "Press Enter to exit"
