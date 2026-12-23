# Build the Windows x64 Vexel app folder, a portable ZIP and the Inno Setup installer.
#
# Usage (PowerShell, from vexel/):
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
#
# Every external command is checked: a failing step stops the build.
# Set VEXEL_REQUIRE_INSTALLER=1 (the release workflow does) to fail when Inno Setup is missing
# instead of producing only the portable ZIP.
#
# Optional Authenticode signing:
#   $env:SIGN_CERT_PFX = "C:\path\to\cert.pfx"
#   $env:SIGN_CERT_PASSWORD = "..."
#   $env:SIGN_TIMESTAMP_URL = "http://timestamp.digicert.com"
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Assert-Exit([string]$What) {
    # Call right after an external program: stop the build when it exited with a non-zero code.
    # (Programs are called directly, never through a wrapper function: PowerShell rewrites
    # arguments such as --version when they pass through a function's $args.)
    if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" }
}

Set-Location (Join-Path $PSScriptRoot "..")

$Version = (Select-String -Path pyproject.toml -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
if (-not $Version) { throw "could not read the version from pyproject.toml" }
$OutDir = "dist\release"
$DistApp = "dist\Vexel"
$Extras = @("--extra", "agent", "--extra", "sem", "--extra", "fluo-formats", "--extra", "cloud")

Write-Host "==> Building Vexel $Version for Windows x64..."
uv lock --check
Assert-Exit "uv lock --check"
Remove-Item -Recurse -Force build\pyinstaller, $DistApp, $OutDir -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

uv run --locked @Extras --with "pyinstaller>=6.10" pyinstaller packaging\vexel.spec --noconfirm --clean --workpath build\pyinstaller
Assert-Exit "pyinstaller"

function Test-Bundle {
    Write-Host "==> Self-check of the bundled app..."
    & "$DistApp\vexel-cli.exe" --version
    Assert-Exit "vexel-cli --version"
    & "$DistApp\vexel-cli.exe" modules | Out-Null
    Assert-Exit "vexel-cli modules"
    # Vexel.exe is a windowed program: PowerShell does not wait for it and it has no console,
    # so wait for the process and read the results from a log file.
    $log = Join-Path $env:TEMP "vexel-selfcheck-$PID.txt"
    Remove-Item $log -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath "$DistApp\Vexel.exe" -ArgumentList @("-m", "vexel.ui.selfcheck", "--smoke", "--log", "`"$log`"") -Wait -PassThru
    if (Test-Path $log) { Get-Content $log | Write-Host }
    if ($p.ExitCode -ne 0) { throw "self-check failed (exit code $($p.ExitCode))" }
}

Test-Bundle

function Sign-Binary([string]$FilePath) {
    if ($env:SIGN_CERT_PFX) {
        if (-not (Test-Path $env:SIGN_CERT_PFX)) { throw "SIGN_CERT_PFX is set but $($env:SIGN_CERT_PFX) does not exist" }
        $ts = if ($env:SIGN_TIMESTAMP_URL) { $env:SIGN_TIMESTAMP_URL } else { "http://timestamp.digicert.com" }
        Write-Host "==> Signing $FilePath..."
        signtool sign /fd SHA256 /f $env:SIGN_CERT_PFX /p $env:SIGN_CERT_PASSWORD /tr $ts /td SHA256 $FilePath
        Assert-Exit "signtool $FilePath"
    }
}

if ($env:SIGN_CERT_PFX) {
    Sign-Binary "$DistApp\Vexel.exe"
    Sign-Binary "$DistApp\vexel-cli.exe"
    Test-Bundle
}

# Portable ZIP (runs without installing)
$ZipName = "Vexel-$Version-windows-x64-portable.zip"
$ZipPath = Join-Path $OutDir $ZipName
Write-Host "==> Creating portable archive: $ZipPath"
Compress-Archive -Path $DistApp -DestinationPath $ZipPath -Force

# Inno Setup installer
$iscc = $null
$cmd = Get-Command iscc -ErrorAction SilentlyContinue
if ($cmd) { $iscc = $cmd.Source }
if (-not $iscc) {
    foreach ($c in @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe")) {
        if (Test-Path $c) { $iscc = $c; break }
    }
}
if ($iscc) {
    Write-Host "==> Compiling Inno Setup installer..."
    & $iscc "/DMyAppVersion=$Version" "packaging\vexel.iss"
    Assert-Exit "Inno Setup"
    $SetupPath = Join-Path $OutDir "Vexel-$Version-windows-x64-setup.exe"
    if (-not (Test-Path $SetupPath)) { throw "Inno Setup finished but $SetupPath is missing" }
    Sign-Binary $SetupPath
} elseif ($env:VEXEL_REQUIRE_INSTALLER -eq "1") {
    throw "Inno Setup (ISCC.exe) not found and VEXEL_REQUIRE_INSTALLER=1"
} else {
    Write-Warning "Inno Setup (ISCC.exe) not found: no setup.exe, only the portable ZIP."
}

# SHA-256 checksums (UTF-8 without BOM, so `sha256sum -c` reads the first line)
$sums = Get-ChildItem -Path $OutDir -File | Where-Object Name -notlike "SHA256SUMS*" | Sort-Object Name | ForEach-Object {
    $h = (Get-FileHash -Algorithm SHA256 -Path $_.FullName).Hash.ToLower()
    "$h  $($_.Name)"
}
$sumsPath = Join-Path (Resolve-Path $OutDir) "SHA256SUMS-windows.txt"
[System.IO.File]::WriteAllText($sumsPath, (($sums -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))

Write-Host "==> Done:"
Get-ChildItem -Path $OutDir | Format-Table Name, Length
