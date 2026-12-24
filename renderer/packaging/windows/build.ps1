# Builds dist\step21-viewer, a folder that runs on any 64-bit Windows 10/11 PC.
# Needs uv; the PCs it is copied to do not.
$ErrorActionPreference = 'Stop'
# ProviderPath, not Path: for a \\wsl.localhost location Path carries a
# "Microsoft.PowerShell.Core\FileSystem::" prefix that .NET rejects.
$renderer = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).ProviderPath
$app = Join-Path $renderer 'dist\step21-viewer'
# A Windows environment of its own: the repository's .venv may be another
# system's (WSL), which uv would otherwise replace.
if (-not $env:UV_PROJECT_ENVIRONMENT) {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $env:LOCALAPPDATA 'step21-render-build\venv'
}
Write-Host "Python environment: $env:UV_PROJECT_ENVIRONMENT"
Push-Location $renderer
try {
    uv run pyinstaller --noconfirm --clean --log-level WARN `
        --distpath dist --workpath build (Join-Path $PSScriptRoot 'step21-viewer.spec')
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
foreach ($name in 'install.ps1', 'install.cmd') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $app
}
# The version, for the installer's message (from the package, not by hand).
Push-Location $renderer
try {
    $version = uv run python -c "import step21_render; print(step21_render.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "cannot read the version ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
$version = "$version".Trim()
Set-Content -LiteralPath (Join-Path $app 'VERSION.txt') -Value $version -Encoding Ascii
# ISO's files are never bundled (ISO licence): install.ps1 copies the user's own.
# One file to hand out: unzip anywhere, double-click install.cmd.
# Zipped on a local disk first, then copied beside the folder.
$zip = Join-Path $renderer "dist\step21-viewer-$version.zip"
$staged = Join-Path ([System.IO.Path]::GetTempPath()) "step21-viewer-$version.zip"
foreach ($old in $staged, $zip) {
    if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Force }
}
# Entry by entry: .NET Framework's CreateFromDirectory names entries with
# backslashes, which the zip format (APPNOTE 4.4.17) does not allow.
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::Open(
    $staged, [System.IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($file in Get-ChildItem -LiteralPath $app -Recurse -File) {
        $relative = $file.FullName.Substring($app.Length).TrimStart('\')
        $entry = 'step21-viewer/' + $relative.Replace('\', '/')
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive, $file.FullName, $entry,
            [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
    }
} finally {
    $archive.Dispose()
}
Copy-Item -LiteralPath $staged -Destination $zip
Remove-Item -LiteralPath $staged
Write-Host "Built $app (version $version)"
Write-Host "Archive $zip"
