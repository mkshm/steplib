<#
.SYNOPSIS
Installs the STEP viewer for the current user and associates .stp and .step.
.DESCRIPTION
Needs no administrator rights: files go to %LOCALAPPDATA%\Programs\step21-viewer
and the association to HKEY_CURRENT_USER. Run with -Uninstall to undo both.

ISO's files are not part of the viewer (ISO licence). If you have them, put
short-names.txt (entity short names, for files that use them) and mim_lf.exp
(the AP242 MIM long form, for the Validity page's AP242 check) beside this
script, or name their folder with -IsoFiles: they are copied to
%LOCALAPPDATA%\step21-render, where the viewer looks for them.
.PARAMETER Uninstall
Remove the viewer and its association.
.PARAMETER RemoveUserData
With -Uninstall: also remove the settings (%APPDATA%\step21-render) and the
copies of ISO's files and kept meshes (%LOCALAPPDATA%\step21-render).
.PARAMETER IsoFiles
A folder holding short-names.txt and/or mim_lf.exp to copy.
.PARAMETER Folder
Where to install.
.PARAMETER Classes
The registry key for associations (another one is for testing).
.PARAMETER Data
Where ISO's files are copied (another one is for testing).
.PARAMETER Settings
The settings folder -RemoveUserData removes (another one is for testing).
#>
param(
    [switch]$Uninstall,
    [switch]$RemoveUserData,
    [string]$IsoFiles = '',
    [string]$Folder = (Join-Path $env:LOCALAPPDATA 'Programs\step21-viewer'),
    [string]$Classes = 'HKCU:\Software\Classes',
    [string]$Data = (Join-Path $env:LOCALAPPDATA 'step21-render'),
    [string]$Settings = (Join-Path $env:APPDATA 'step21-render')
)
$ErrorActionPreference = 'Stop'
$exeName = 'step21-viewer.exe'
$progId = 'step21.viewer'
$extensions = '.stp', '.step'
$exe = Join-Path $Folder $exeName
# ISO's files: name, and what the viewer needs them for.
$isoNeeds = [ordered]@{
    'short-names.txt' = 'files that use short entity names'
    'mim_lf.exp' = "the Validity page's AP242 check"
}
$here = $PSScriptRoot.TrimEnd('\')
$Folder = $Folder.TrimEnd('\')

function Set-Default([string]$key, [string]$value) {
    New-Item -Path $key -Force | Out-Null
    Set-Item -LiteralPath $key -Value $value
}

function Get-Default([string]$key) {
    if (Test-Path -LiteralPath $key) { (Get-Item -LiteralPath $key).GetValue('') }
}

function Update-Explorer {
    $api = '[DllImport("shell32.dll")] public static extern void ' +
        'SHChangeNotify(int e, uint f, IntPtr a, IntPtr b);'
    $shell = Add-Type -MemberDefinition $api -Name Shell -Namespace Step21 -PassThru
    $shell::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
}

function Remove-App {
    # Only ever delete a folder that is this program's.
    if (-not (Test-Path -LiteralPath $exe)) { return }
    $running = Get-Process -Name 'step21-viewer' -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -eq $exe }
    if ($running) { throw 'The viewer is running: close it and try again.' }
    foreach ($item in '_internal', $exeName, 'install.cmd', 'install.ps1', 'VERSION.txt') {
        $path = Join-Path $Folder $item
        if (Test-Path -LiteralPath $path) {
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }
}

if ($Uninstall) {
    Remove-App
    if ((Test-Path -LiteralPath $Folder) -and -not (Get-ChildItem -LiteralPath $Folder -Force)) {
        # The folder itself stays if a window is open in it.
        Remove-Item -LiteralPath $Folder -Force -ErrorAction SilentlyContinue
    }
    foreach ($extension in $extensions) {
        $key = "$Classes\$extension"
        if ((Get-Default $key) -eq $progId) {
            # (Remove-ItemProperty cannot remove a default value.)
            (Get-Item -LiteralPath $key).OpenSubKey('', $true).DeleteValue('', $false)
        }
        if (Test-Path -LiteralPath "$key\OpenWithProgids") {
            Remove-ItemProperty -LiteralPath "$key\OpenWithProgids" -Name $progId `
                -ErrorAction SilentlyContinue
        }
    }
    foreach ($key in "$Classes\$progId", "$Classes\Applications\$exeName") {
        if (Test-Path -LiteralPath $key) { Remove-Item -LiteralPath $key -Recurse -Force }
    }
    Update-Explorer
    if ($RemoveUserData) {
        foreach ($path in $Settings, $Data) {
            if (Test-Path -LiteralPath $path) {
                Remove-Item -LiteralPath $path -Recurse -Force
                Write-Host "Removed $path"
            }
        }
    } elseif ((Test-Path -LiteralPath $Settings) -or (Test-Path -LiteralPath $Data)) {
        Write-Host 'Your settings, ISO files and kept meshes were left; -RemoveUserData removes them.'
    }
    Write-Host 'The STEP viewer was removed.'
    exit 0
}

if ($IsoFiles -and -not (Test-Path -LiteralPath $IsoFiles -PathType Container)) {
    throw "-IsoFiles: $IsoFiles is not a folder."
}
if (-not (Test-Path -LiteralPath (Join-Path $here $exeName))) {
    throw "$exeName is not beside this script: run the copy that build.ps1 made."
}
if ($here -ne $Folder) {
    Remove-App
    New-Item -ItemType Directory -Path $Folder -Force | Out-Null
    Copy-Item -Path (Join-Path $here '*') -Destination $Folder -Recurse -Force
}
$command = '"{0}" "%1"' -f $exe
Set-Default "$Classes\$progId" 'STEP model'
Set-Default "$Classes\$progId\DefaultIcon" ('"{0}",0' -f $exe)
Set-Default "$Classes\$progId\shell\open\command" $command
Set-Default "$Classes\Applications\$exeName" ''
New-ItemProperty -Path "$Classes\Applications\$exeName" -Name FriendlyAppName `
    -Value 'STEP viewer' -Force | Out-Null
Set-Default "$Classes\Applications\$exeName\shell\open\command" $command
New-Item -Path "$Classes\Applications\$exeName\SupportedTypes" -Force | Out-Null
foreach ($extension in $extensions) {
    $key = "$Classes\$extension"
    if (-not (Test-Path -LiteralPath $key)) { New-Item -Path $key -Force | Out-Null }
    # Another program's association, this user's or the PC's, is left alone.
    $taken = (Get-Default $key) -or (Get-Default "Registry::HKEY_CLASSES_ROOT\$extension")
    if (-not $taken) { Set-Item -LiteralPath $key -Value $progId }
    if (-not (Test-Path -LiteralPath "$key\OpenWithProgids")) {
        New-Item -Path "$key\OpenWithProgids" | Out-Null
    }
    New-ItemProperty -LiteralPath "$key\OpenWithProgids" -Name $progId -Value '' -Force | Out-Null
    New-ItemProperty -Path "$Classes\Applications\$exeName\SupportedTypes" `
        -Name $extension -Value '' -Force | Out-Null
}
Update-Explorer

# ISO's files, from -IsoFiles or from beside this script.
$sources = @($here)
if ($IsoFiles) { $sources = @((Resolve-Path -LiteralPath $IsoFiles).ProviderPath) + $sources }
foreach ($name in $isoNeeds.Keys) {
    $found = $sources | ForEach-Object { Join-Path $_ $name } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
        Select-Object -First 1
    $target = Join-Path $Data $name
    if ($found) {
        New-Item -ItemType Directory -Path $Data -Force | Out-Null
        Copy-Item -LiteralPath $found -Destination $target -Force
        Write-Host "Copied $name to $Data (for $($isoNeeds[$name]))."
    } elseif (Test-Path -LiteralPath $target) {
        Write-Host "Kept the $name already in $Data."
    } else {
        Write-Host ("No ${name}: put ISO's copy in $Data (or beside install.ps1 and " +
            "run it again) for $($isoNeeds[$name]).")
    }
}

$version = Join-Path $Folder 'VERSION.txt'
if (Test-Path -LiteralPath $version) {
    $number = Get-Content -LiteralPath $version -TotalCount 1
    Write-Host "Installed STEP viewer $number in $Folder"
} else {
    Write-Host "Installed in $Folder"
}
Write-Host 'Double-click a .stp or .step file. If Windows asks, choose "STEP viewer" and "Always".'
