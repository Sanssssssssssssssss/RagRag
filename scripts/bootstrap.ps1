$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $ProjectRoot '.cache\uv'
$env:UV_LINK_MODE = 'copy'
$env:PYTHONIOENCODING = 'utf-8'
$VendorPath = Join-Path $ProjectRoot 'vendor\haystack'
if (-not (Test-Path -LiteralPath $VendorPath)) {
    git clone --branch v3.4.0 --depth 1 https://github.com/deepset-ai/haystack.git $VendorPath
    if ($LASTEXITCODE -ne 0) { throw 'Haystack clone failed.' }
}
$Revision = git -C $VendorPath rev-parse HEAD
if ($Revision.Trim() -ne '072bf84be8cdd1fe1e0f821ae84e6e89e20d2a07') {
    throw 'Haystack is on a different revision. Inspect it before changing the checkout.'
}
Push-Location $ProjectRoot
try {
    $LocalUv = Join-Path $ProjectRoot '.venv\Scripts\uv.exe'
    $UvCommand = if (Test-Path -LiteralPath $LocalUv) { $LocalUv } else { 'uv' }
    $UvVersionText = & $UvCommand --version
    if ($UvVersionText -notmatch 'uv (\d+\.\d+\.\d+)' -or [version]$Matches[1] -lt [version]'0.13.3') {
        throw 'This lockfile requires uv 0.13.3 or newer.'
    }
    & $UvCommand sync --locked --inexact --python 3.13
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & '.\.venv\Scripts\hatch.exe' --version
    & '.\.venv\Scripts\pytest.exe' -q
    if ($LASTEXITCODE -ne 0) { throw 'Project checks failed.' }
} finally {
    Pop-Location
}
