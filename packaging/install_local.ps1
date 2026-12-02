param(
    [Parameter(Mandatory)][string]$Archive,
    [Parameter(Mandatory)][string]$Destination,
    [Parameter(Mandatory)][string]$LocalConfig,
    [string]$Shortcut,
    [string]$CudaPython,
    [string]$BuildRoot = 'D:\MMDWork\LyricVMD-app-build'
)

$ErrorActionPreference = 'Stop'
$BuildRoot = [IO.Path]::GetFullPath($BuildRoot)
$Destination = [IO.Path]::GetFullPath($Destination)
if ([IO.Path]::GetPathRoot($BuildRoot) -ieq 'C:\' -or [IO.Path]::GetPathRoot($Destination) -ieq 'C:\') {
    throw 'Use a non-C: build and installation directory.'
}
if (Test-Path -LiteralPath $Destination) { throw "Destination already exists: $Destination" }
$env:TEMP = $env:TMP = $env:TMPDIR = Join-Path $BuildRoot 'tmp'
[void][IO.Directory]::CreateDirectory($env:TEMP)
$staging = Join-Path $BuildRoot ('install-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($staging)
& tar.exe -xf (Resolve-Path -LiteralPath $Archive).Path -C $staging
if ($LASTEXITCODE -ne 0) { throw 'Could not extract the portable archive.' }
$extracted = Join-Path $staging 'LyricVMD_Portable'
$exe = Join-Path $Destination 'LyricVMD.exe'
$icon = Join-Path $Destination 'app\assets\lyricvmd.ico'
if (-not (Test-Path -LiteralPath "$extracted\LyricVMD.exe") -or
    -not (Test-Path -LiteralPath "$extracted\app\assets\lyricvmd.ico")) {
    throw 'Incomplete portable archive.'
}
$config = Get-Content -LiteralPath $LocalConfig -Raw -Encoding UTF8 | ConvertFrom-Json
if ($CudaPython) {
    $cuda = (Resolve-Path -LiteralPath $CudaPython).Path
    $config | Add-Member -NotePropertyName cuda_python -NotePropertyValue $cuda -Force
}
[IO.File]::WriteAllText("$extracted\config.json", ($config | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding($false)))
[void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Destination))
Move-Item -LiteralPath $extracted -Destination $Destination
Remove-Item -LiteralPath $staging
if ($Shortcut) {
    $Shortcut = [IO.Path]::GetFullPath($Shortcut)
    if ([IO.Path]::GetExtension($Shortcut) -ine '.lnk') { throw 'Specify a Windows .lnk shortcut.' }
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut($Shortcut)
    $link.TargetPath = $exe
    $link.WorkingDirectory = $Destination
    $link.IconLocation = "$icon,0"
    $link.Description = 'LyricVMD'
    $link.Save()
    $check = $shell.CreateShortcut($Shortcut)
    if (-not (Test-Path -LiteralPath $Shortcut) -or $check.TargetPath -ne $exe -or
        -not (Test-Path -LiteralPath $check.TargetPath) -or $check.IconLocation -ne "$icon,0" -or
        -not (Test-Path -LiteralPath $icon)) {
        throw 'Windows shortcut verification failed.'
    }
    [PSCustomObject]@{ Shortcut=$Shortcut; Target=$check.TargetPath; Icon=$check.IconLocation }
}
Write-Output "Installed $exe"
