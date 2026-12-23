# Build Windows x64 Vexel executable, portable ZIP, and Inno Setup installer.
#
# Usage (PowerShell, from vexel/):
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
#
# Optional Authenticode signing:
#   $env:SIGN_CERT_PFX = "C:\path\to\cert.pfx"
#   $env:SIGN_CERT_PASSWORD = "..."
#   $env:SIGN_TIMESTAMP_URL = "http://timestamp.digicert.com"
$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

$Version = (uv run --no-sync python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])").Trim()
$OutDir = "dist\release"
$DistApp = "dist\Vexel"

Write-Host "==> Building Vexel $Version for Windows x64..."
uv lock --check
Remove-Item -Recurse -Force build, $DistApp, $OutDir -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

uv run --locked --extra agent --extra sem --with "pyinstaller>=6.10" `
    pyinstaller packaging\vexel.spec --noconfirm --clean

Write-Host "==> Running startup smoke test on bundled CLI..."
& "$DistApp\vexel-cli.exe" --version
& "$DistApp\vexel-cli.exe" modules | Out-Null

function Sign-Binary([string]$FilePath) {
    if ($env:SIGN_CERT_PFX -and (Test-Path $env:SIGN_CERT_PFX)) {
        $ts = if ($env:SIGN_TIMESTAMP_URL) { $env:SIGN_TIMESTAMP_URL } else { "http://timestamp.digicert.com" }
        Write-Host "==> Signing $FilePath..."
        signtool sign /fd SHA256 /f $env:SIGN_CERT_PFX /p $env:SIGN_CERT_PASSWORD /tr $ts /td SHA256 $FilePath
    }
}

Sign-Binary "$DistApp\Vexel.exe"
Sign-Binary "$DistApp\vexel-cli.exe"

# Always produce a portable ZIP (runs with zero installation)
$ZipName = "Vexel-$Version-windows-x64-portable.zip"
$ZipPath = Join-Path $OutDir $ZipName
Write-Host "==> Creating portable archive: $ZipPath"
Compress-Archive -Path $DistApp -DestinationPath $ZipPath -Force

# Build Inno Setup installer when ISCC is available (installed on GitHub windows-latest)
$iscc = Get-Command iscc -ErrorAction SilentlyContinue
if (-not $iscc) {
    $candidates = @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $iscc = $c; break }
    }
}

if ($iscc) {
    Write-Host "==> Compiling Inno Setup installer..."
    & $iscc "/DMyAppVersion=$Version" "packaging\vexel.iss"
    $SetupPath = Join-Path $OutDir "Vexel-$Version-windows-x64-setup.exe"
    if (Test-Path $SetupPath) {
        Sign-Binary $SetupPath
    }
} else {
    Write-Host "==> Inno Setup (ISCC.exe) not found; skipped setup.exe (portable ZIP is ready)."
}

# SHA-256 checksums
$sums = Get-ChildItem -Path $OutDir -File | Sort-Object Name | ForEach-Object {
    $h = (Get-FileHash -Algorithm SHA256 -Path $_.FullName).Hash.ToLower()
    "$h  $($_.Name)"
}
Set-Content -Path (Join-Path $OutDir "SHA256SUMS-windows.txt") -Value $sums -Encoding UTF8

Write-Host "==> Done:"
Get-ChildItem -Path $OutDir | Format-Table Name, Length
