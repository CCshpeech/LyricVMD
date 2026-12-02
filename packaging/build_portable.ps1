[CmdletBinding()]
param(
    [string]$BuildRoot = 'D:\MMDWork\LyricVMD-app-build',
    [string]$BuildPython,
    [string]$SeedSitePackages,
    [string]$VcRedistRoot,
    [string]$ReleaseDir,
    [switch]$RuntimeOnly,
    [switch]$ReuseRuntime
)

$ErrorActionPreference = 'Stop'
$source = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$BuildRoot = [IO.Path]::GetFullPath($BuildRoot)
if ([IO.Path]::GetPathRoot($BuildRoot) -ieq 'C:\') { throw 'Use a non-C: build directory.' }
if (-not $ReleaseDir) {
    $ReleaseDir = Join-Path (Split-Path (Split-Path $source)) 'deliverables\LyricVMD_Release'
}
$dirs = @{
    TEMP='tmp'; TMP='tmp'; TMPDIR='tmp'; PIP_CACHE_DIR='pip'; HF_HOME='hf'; TORCH_HOME='torch'
    NLTK_DATA='nltk'; XDG_CACHE_HOME='xdg'; NUMBA_CACHE_DIR='numba'; MPLCONFIGDIR='matplotlib'
    PYTHONPYCACHEPREFIX='pycache'
}
foreach ($key in $dirs.Keys) {
    $dir = Join-Path $BuildRoot $dirs[$key]
    [void][IO.Directory]::CreateDirectory($dir)
    Set-Item -LiteralPath "Env:$key" -Value $dir
}
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PIP_CONFIG_FILE = 'NUL'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}

function Remove-BuildTree([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        $resolved = (Resolve-Path -LiteralPath $Path).Path
        if (-not $resolved.StartsWith($BuildRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove outside build root: $resolved"
        }
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}

$runtime = Join-Path $BuildRoot 'runtime-cache'
$archive = Join-Path $BuildRoot 'python-3.11.9-embed.zip'
$expected = '009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b'
$lock = Join-Path $PSScriptRoot 'requirements-portable.lock'
$cacheStamp = (Get-FileHash -LiteralPath $lock).Hash

if ($ReuseRuntime) {
    if ((Get-Content -LiteralPath "$runtime\runtime-lock.sha256" -Raw).Trim() -ne $cacheStamp) {
        throw 'Runtime cache was built with a different lock file.'
    }
} else {
    if (-not (Test-Path -LiteralPath $archive)) {
        Invoke-Checked 'curl.exe' @('--fail', '--location', '--retry', '3', '--output', "$archive.part",
            'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip')
        Move-Item -LiteralPath "$archive.part" -Destination $archive
    }
    if ((Get-FileHash -LiteralPath $archive).Hash -ne $expected) { throw 'Python archive SHA-256 mismatch.' }
    Remove-BuildTree $runtime
    Expand-Archive -LiteralPath $archive -DestinationPath $runtime
    $site = Join-Path $runtime 'Lib\site-packages'
    [void][IO.Directory]::CreateDirectory($site)
    # Every search entry is relative to the embeddable interpreter.
    [IO.File]::WriteAllLines("$runtime\python311._pth",
        @('python311.zip', '.', 'Lib\site-packages', '..', 'import site'), [Text.Encoding]::ASCII)
    if ($SeedSitePackages) {
        $allowed = @{}
        foreach ($line in Get-Content -LiteralPath $lock) {
            if ($line -match '^([^#]+)==(.+)$') {
                $allowed[($Matches[1] -replace '[-_.]+','_').ToLowerInvariant()] = $Matches[2]
            }
        }
        foreach ($item in Get-ChildItem -LiteralPath $SeedSitePackages -Directory -Filter '*.dist-info') {
            if ($item.Name -notmatch '^(.+)-([^-]+)\.dist-info$') { continue }
            $name = ($Matches[1] -replace '[-_.]+','_').ToLowerInvariant()
            $version = $Matches[2]
            if (-not $allowed.ContainsKey($name)) { continue }
            if ($version -ne $allowed[$name] -and "$version+cpu" -ne $allowed[$name]) {
                throw "Seed $name $version does not match the lock."
            }
            $allowed.Remove($name)
            foreach ($entry in Import-Csv -LiteralPath (Join-Path $item.FullName 'RECORD') -Header Path,Hash,Size) {
                $rel = $entry.Path
                if ($rel -match '(?:^|/)\.\.(?:/|$)|(?:^|/)__pycache__/|\.pyc$|^torch/include/|^torch/lib/.*\.lib$|/direct_url\.json$') {
                    continue
                }
                $src = Join-Path $SeedSitePackages $rel.Replace('/', '\')
                if (-not [IO.File]::Exists($src)) { continue }
                $dst = Join-Path $site $rel.Replace('/', '\')
                [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dst))
                [IO.File]::Copy($src, $dst, $true)
            }
        }
        if ($allowed.Count) { throw ('Missing from seed site-packages: ' + ($allowed.Keys -join ', ')) }
    } else {
        if (-not $BuildPython) { throw 'Pass -BuildPython with an x64 Python 3.11 that has pip.' }
        Invoke-Checked $BuildPython @('-B', '-m', 'pip', 'install', '--target', $site, '--no-deps', '--no-compile',
            '--extra-index-url', 'https://download.pytorch.org/whl/cpu', '-r', $lock)
        Remove-BuildTree "$site\torch\include"
        Get-ChildItem -LiteralPath "$site\torch\lib" -Filter '*.lib' -File | Remove-Item
        Remove-BuildTree "$site\bin"
    }
    if (-not $VcRedistRoot) {
        $visualStudio = Join-Path $env:ProgramFiles 'Microsoft Visual Studio'
        $VcRedistRoot = Get-ChildItem -Path "$visualStudio\*\*\VC\Redist\MSVC\*" -Directory -ErrorAction SilentlyContinue |
            Where-Object { Test-Path -LiteralPath "$($_.FullName)\x64\Microsoft.VC143.CRT\msvcp140.dll" } |
            Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $VcRedistRoot) { throw 'Provide the Visual Studio MSVC x64 redistributable directory with -VcRedistRoot.' }
    Copy-Item -Path "$VcRedistRoot\x64\Microsoft.VC143.CRT\*.dll" -Destination $runtime -Force
    Copy-Item -Path "$VcRedistRoot\x64\Microsoft.VC143.OpenMP\vcomp140.dll" -Destination $runtime -Force
    Invoke-Checked "$runtime\python.exe" @('-I', '-B', "$PSScriptRoot\patch_whisper.py", $site)
    Invoke-Checked "$runtime\python.exe" @('-I', '-B', '-c',
        "import torch, torchaudio, demucs, pypinyin, pyopenjtalk, g2pk2, faster_whisper, soundfile, scipy, lightning, onnxruntime; assert torch.version.cuda is None; print(torch.__version__)")
    [IO.File]::WriteAllText("$runtime\runtime-lock.sha256", $cacheStamp)
}
if ($RuntimeOnly) { return }

$release = Join-Path $BuildRoot 'release\LyricVMD_Portable'
Remove-BuildTree $release
[void][IO.Directory]::CreateDirectory($release)
Copy-Item -LiteralPath $runtime -Destination "$release\runtime" -Recurse
Remove-Item -LiteralPath "$release\runtime\runtime-lock.sha256"
foreach ($file in (Get-ChildItem -LiteralPath $source -File | Where-Object {
    $_.Extension -in '.py', '.json' -and $_.Name -notlike 'test_*' -and $_.Name -ne 'config.json'
})) { Copy-Item -LiteralPath $file.FullName -Destination $release }
foreach ($name in @('app', 'languages')) {
    $from = Join-Path $source $name
    foreach ($file in Get-ChildItem -LiteralPath $from -File -Recurse) {
        if ($file.FullName -match '[\\/]__pycache__[\\/]|\.pyc$') { continue }
        $dest = Join-Path "$release\$name" $file.FullName.Substring($from.Length + 1)
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
        Copy-Item -LiteralPath $file.FullName -Destination $dest
    }
}
Copy-Item -Path "$PSScriptRoot\distribution\*.txt" -Destination $release
Copy-Item -LiteralPath "$source\LICENSE" -Destination "$release\LICENSE.txt"
Copy-Item -LiteralPath $lock -Destination $release
foreach ($dir in @('models', 'tools')) {
    [void][IO.Directory]::CreateDirectory("$release\$dir")
    [IO.File]::WriteAllText("$release\$dir\README.txt", 'Install from the LyricVMD Models page.')
}
$compiler = Join-Path $env:SystemRoot 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
Invoke-Checked $compiler @('/nologo', '/optimize+', '/target:winexe', '/platform:x64',
    '/reference:System.Windows.Forms.dll', "/win32icon:$release\app\assets\lyricvmd.ico",
    "/out:$release\LyricVMD.exe", "$PSScriptRoot\Launcher.cs")
$zipName = 'LyricVMD_v1.0.0_Win64_Portable.zip'
[void][IO.Directory]::CreateDirectory($ReleaseDir)
$zip = Join-Path $ReleaseDir $zipName
$temporaryZip = Join-Path $BuildRoot 'release\portable-staged.zip'
Invoke-Checked "$runtime\python.exe" @('-I', '-B', "$PSScriptRoot\make_zip.py", $release, $temporaryZip)
[IO.File]::Copy($temporaryZip, $zip, $true)
$hash = (Get-FileHash -LiteralPath $zip).Hash.ToLowerInvariant()
[IO.File]::WriteAllText((Join-Path $ReleaseDir 'SHA256SUMS.txt'), "$hash  $zipName`n", [Text.Encoding]::ASCII)
[PSCustomObject]@{ Zip=$zip; Sha256=$hash; ZipBytes=(Get-Item -LiteralPath $zip).Length
    UnpackedBytes=(Get-ChildItem -LiteralPath $release -File -Recurse | Measure-Object Length -Sum).Sum }
