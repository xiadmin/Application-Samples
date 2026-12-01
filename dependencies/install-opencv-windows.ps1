[CmdletBinding()]
param(
    [string] $OpenCvVersion = '4.14.0',
    [string] $OpenCvSha256 = '5f266a8b73bed535962d7e861a6457e32a0dd5f463ad0a7cf8707a135469be63',
    [ValidateSet('User', 'Machine')]
    [string] $Scope = 'User',
    [string] $InstallRoot = 'C:\tools',
    [string] $DownloadDir,
    [switch] $SelfElevate,
    [string] $TranscriptPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

trap {
    if ($TranscriptPath) {
        Write-Host "ERROR: $_"
        try { Stop-Transcript | Out-Null } catch { }
    }
    break
}

function Test-PathListContains {
    param([string] $PathList, [string] $Directory)
    $wanted = $Directory.TrimEnd('\')
    foreach ($entry in ($PathList -split ';')) {
        if ($entry -and ([Environment]::ExpandEnvironmentVariables($entry).TrimEnd('\') -ieq $wanted)) {
            return $true
        }
    }
    return $false
}

function Test-DirectoryWritable {
    param([string] $Directory)
    try {
        New-Item -ItemType Directory -Force -Path $Directory | Out-Null
        $probe = Join-Path $Directory ".write-test-$PID"
        [IO.File]::WriteAllText($probe, '')
        Remove-Item -LiteralPath $probe
        return $true
    }
    catch {
        return $false
    }
}

function Get-InstalledOpenCvVersion {
    param([string] $BuildDir)
    $versionFile = Join-Path $BuildDir 'OpenCVConfig-version.cmake'
    if (-not (Test-Path -LiteralPath $versionFile)) { return $null }
    foreach ($line in (Get-Content -LiteralPath $versionFile)) {
        if ($line -match '^\s*set\(\s*OpenCV_VERSION\s+"?([0-9][0-9.]*)"?\s*\)') {
            return $Matches[1]
        }
    }
    return $null
}

function Get-Sha256 {
    param([string] $Path)
    $fullPath = (Resolve-Path -LiteralPath $Path).ProviderPath
    $stream = [System.IO.File]::OpenRead($fullPath)
    try {
        $sha256 = [System.Security.Cryptography.SHA256]::Create()
        try {
            $hash = $sha256.ComputeHash($stream)
        } finally {
            $sha256.Dispose()
        }
    } finally {
        $stream.Dispose()
    }
    return ([System.BitConverter]::ToString($hash) -replace '-', '').ToLowerInvariant()
}

if ($OpenCvSha256 -notmatch '^[0-9a-fA-F]{64}$') {
    throw "-OpenCvSha256 must be the 64 hexadecimal digits of the installer's SHA-256 hash."
}
$OpenCvSha256 = $OpenCvSha256.ToLowerInvariant()
if (-not $DownloadDir) {
    $DownloadDir = Join-Path $PSScriptRoot 'cache\downloads'
}
$DownloadDir = [IO.Path]::GetFullPath($DownloadDir)
$InstallRoot = [IO.Path]::GetFullPath($InstallRoot)
$installerName = "opencv-$OpenCvVersion-windows.exe"
$installerUrl = "https://github.com/opencv/opencv/releases/download/$OpenCvVersion/$installerName"
$openCvRoot = Join-Path $InstallRoot 'opencv'
$openCvBuild = Join-Path $openCvRoot 'build'

$elevationReasons = @()
if ($Scope -eq 'Machine' -and -not $env:GITHUB_ENV) { $elevationReasons += '-Scope Machine' }
if (-not (Test-DirectoryWritable $InstallRoot)) { $elevationReasons += "writing to $InstallRoot" }
if (-not (Test-DirectoryWritable $DownloadDir)) { $elevationReasons += "writing to $DownloadDir" }

$principal = New-Object Security.Principal.WindowsPrincipal(
    [Security.Principal.WindowsIdentity]::GetCurrent())
$isAdministrator = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if ($elevationReasons.Count -gt 0 -and -not $isAdministrator) {
    $reason = $elevationReasons -join ' and '
    if (-not $SelfElevate) {
        throw "$reason needs Administrator rights. Run PowerShell as Administrator and start the script again, add -SelfElevate, or choose -Scope User and an -InstallRoot you can write to."
    }

    $log = Join-Path ([IO.Path]::GetTempPath()) "install-opencv-windows-$PID.log"
    $childArgs = @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"",
        '-OpenCvVersion', $OpenCvVersion, '-OpenCvSha256', $OpenCvSha256, '-Scope', $Scope,
        '-InstallRoot', "`"$InstallRoot`"", '-DownloadDir', "`"$DownloadDir`"",
        '-TranscriptPath', "`"$log`"")
    Write-Host "Asking for Administrator rights ($reason)..."
    try {
        $child = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList $childArgs
    }
    catch {
        throw "Administrator rights were not granted: $($_.Exception.Message)"
    }
    if (Test-Path $log) {
        Get-Content $log | Write-Host
        Remove-Item $log -ErrorAction SilentlyContinue
    }
    if ($child.ExitCode -ne 0) {
        throw "The elevated OpenCV install failed with exit code $($child.ExitCode)."
    }
    if (-not $env:GITHUB_ENV) {
        $env:OpenCV_DIR = [Environment]::GetEnvironmentVariable('OpenCV_DIR', $Scope)
    }
    return
}

if ($TranscriptPath) {
    Start-Transcript -Path $TranscriptPath -Force | Out-Null
}

$installedVersion = Get-InstalledOpenCvVersion $openCvBuild
$needsInstall = $true
if ($installedVersion -eq $OpenCvVersion) {
    Write-Host "OpenCV $OpenCvVersion is already installed in $openCvRoot."
    $needsInstall = $false
}
elseif ($installedVersion) {
    Write-Warning "OpenCV $installedVersion is installed in $openCvRoot; replacing it with the pinned version $OpenCvVersion."
}
elseif (Test-Path -LiteralPath $openCvRoot) {
    throw "$openCvRoot exists but holds no OpenCV CMake package (build\OpenCVConfig-version.cmake). Remove it, or choose another -InstallRoot."
}

$chocolateyRoot = if ($env:ChocolateyInstall) { $env:ChocolateyInstall } else { Join-Path $env:ProgramData 'chocolatey' }
if (Test-Path -LiteralPath (Join-Path $chocolateyRoot 'lib\opencv')) {
    Write-Host "Note: a Chocolatey 'opencv' package is also registered. To remove it, run 'choco uninstall opencv' from an Administrator PowerShell."
}

if ($needsInstall) {
    $installer = Join-Path $DownloadDir $installerName
    if (Test-Path -LiteralPath $installer) {
        $cachedSha256 = Get-Sha256 $installer
        if ($cachedSha256 -ne $OpenCvSha256) {
            throw "The cached installer $installer has SHA256 $cachedSha256, but the script expects $OpenCvSha256. The file is damaged or was tampered with. Delete it to download it again."
        }
        Write-Host "Reusing verified cached $installerName."
    }
    else {
        $partial = "$installer.partial"
        Write-Host "Downloading $installerUrl"
        [Net.ServicePointManager]::SecurityProtocol =
            [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        $savedProgress = $ProgressPreference
        $ProgressPreference = 'SilentlyContinue'
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $installerUrl -OutFile $partial
        }
        finally {
            $ProgressPreference = $savedProgress
        }
        $downloadedSha256 = Get-Sha256 $partial
        if ($downloadedSha256 -ne $OpenCvSha256) {
            Remove-Item -LiteralPath $partial -ErrorAction SilentlyContinue
            throw "The downloaded $installerName has SHA256 $downloadedSha256, but the script expects $OpenCvSha256. It was deleted and not run."
        }
        Move-Item -LiteralPath $partial -Destination $installer -Force
        Write-Host "Downloaded and verified $installerName."
    }

    if ($installedVersion) {
        Remove-Item -LiteralPath $openCvRoot -Recurse -Force
    }
    Write-Host "Unpacking OpenCV $OpenCvVersion into $openCvRoot."
    $extract = Start-Process -FilePath $installer -ArgumentList "-o`"$InstallRoot`"", '-y' -Wait -PassThru
    if ($extract.ExitCode -ne 0) {
        Remove-Item -LiteralPath $openCvRoot -Recurse -Force -ErrorAction SilentlyContinue
        throw "Unpacking $installerName into $InstallRoot failed with exit code $($extract.ExitCode). The archive holds paths of about 155 characters below <InstallRoot>, so a long -InstallRoot exceeds the Windows 260-character path limit; choose a short one such as C:\tools."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $openCvBuild 'OpenCVConfig.cmake'))) {
        throw "Unpacking finished, but $openCvBuild\OpenCVConfig.cmake is missing."
    }
    $unpackedVersion = Get-InstalledOpenCvVersion $openCvBuild
    if ($unpackedVersion -ne $OpenCvVersion) {
        throw "The unpacked OpenCV reports version '$unpackedVersion', expected $OpenCvVersion."
    }
}

$openCvBin = Get-ChildItem (Join-Path $openCvBuild 'x64\vc*\bin') -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending | Select-Object -First 1
if (-not $openCvBin) {
    throw "OpenCV binaries not found under $openCvBuild\x64."
}
$openCvBinDir = $openCvBin.FullName

if ($env:GITHUB_ENV) {
    "OpenCV_DIR=$openCvBuild" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
    $openCvBinDir | Out-File -FilePath $env:GITHUB_PATH -Append -Encoding utf8
    Write-Host 'Wrote OpenCV_DIR to GITHUB_ENV and the OpenCV bin folder to GITHUB_PATH.'
}
else {
    if ($Scope -eq 'Machine') {
        $envKey = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey(
            'SYSTEM\CurrentControlSet\Control\Session Manager\Environment', $true)
    }
    else {
        $envKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    }
    try {
        $rawPath = [string]$envKey.GetValue('Path', '',
            [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        if (Test-PathListContains $rawPath $openCvBinDir) {
            Write-Host "$Scope PATH already contains $openCvBinDir."
        }
        else {
            $newPath = if ($rawPath) { "$openCvBinDir;$rawPath" } else { $openCvBinDir }
            $envKey.SetValue('Path', $newPath, [Microsoft.Win32.RegistryValueKind]::ExpandString)
            Write-Host "Added $openCvBinDir to the $Scope PATH."
        }
    }
    finally {
        $envKey.Close()
    }

    [Environment]::SetEnvironmentVariable('OpenCV_DIR', $openCvBuild, $Scope)

    $env:OpenCV_DIR = $openCvBuild
    if (-not (Test-PathListContains $env:Path $openCvBinDir)) {
        $env:Path = "$openCvBinDir;$env:Path"
    }
    Write-Host 'Restart open terminals and IDEs so that they see the new OpenCV_DIR and PATH.'
}

Write-Host ''
Write-Host "OpenCV version : $OpenCvVersion"
Write-Host "Installer      : $installerUrl"
Write-Host "SHA256         : $OpenCvSha256"
Write-Host "OpenCV_DIR     : $openCvBuild"
Write-Host "OpenCV bin     : $openCvBinDir"

if ($TranscriptPath) {
    Stop-Transcript | Out-Null
}
