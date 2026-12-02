param(
    [Parameter(Mandatory)][string]$Archive,
    [Parameter(Mandatory)][string]$Config,
    [Parameter(Mandatory)][string]$Pmx,
    [string]$BuildRoot = 'D:\MMDWork\LyricVMD-app-build'
)

$ErrorActionPreference = 'Stop'
$BuildRoot = [IO.Path]::GetFullPath($BuildRoot)
if ([IO.Path]::GetPathRoot($BuildRoot) -ieq 'C:\') { throw 'Use a non-C: build directory.' }
$env:MMD_WORK_ROOT = $BuildRoot
$env:TEMP = $env:TMP = $env:TMPDIR = Join-Path $BuildRoot 'tmp'
[void][IO.Directory]::CreateDirectory($env:TEMP)
$env:LYRICVMD_TEST_CONFIG = (Resolve-Path -LiteralPath $Config).Path
$env:LYRICVMD_TEST_PMX = (Resolve-Path -LiteralPath $Pmx).Path
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
foreach ($key in @('PYTHONPATH','PYTHONHOME','PIP_CACHE_DIR','HF_HOME','TORCH_HOME',
    'NLTK_DATA','XDG_CACHE_HOME','NUMBA_CACHE_DIR','MPLCONFIGDIR','PYTHONPYCACHEPREFIX','LYRICVMD_MMS_DIR',
    'LYRICVMD_DEMUCS_DIR','LYRICVMD_OFFLINE')) {
    Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
}
# Build the Unicode path without relying on the PowerShell 5.1 file encoding.
$name = -join ([char[]](0x4e2d,0x6587,0x30c6,0x30b9,0x30c8,0x20,0x8def,0x5f84))
$directory = Join-Path $BuildRoot ($name + ' ' + [guid]::NewGuid().ToString('N').Substring(0,8))
[void][IO.Directory]::CreateDirectory($directory)
& tar.exe -xf (Resolve-Path -LiteralPath $Archive).Path -C $directory
if ($LASTEXITCODE -ne 0) { throw 'Could not extract the portable archive.' }
$portable = Join-Path $directory 'LyricVMD_Portable'
if (Test-Path "$portable\config.json") { throw 'The distribution includes local configuration.' }
if (Get-ChildItem -LiteralPath "$portable\models" -File -Recurse | Where-Object Name -ne 'README.txt') {
    throw 'The distribution includes downloaded models.'
}
$socket = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
$socket.Start()
$port = $socket.LocalEndpoint.Port
$socket.Stop()
$process = Start-Process -FilePath "$portable\LyricVMD.exe" -ArgumentList '--no-browser','--port',$port -WorkingDirectory $portable -WindowStyle Hidden -PassThru
$sessionPath = "$portable\cache\listen-$port.json"
$env:LYRICVMD_TEST_SESSION = $sessionPath
try {
    $until = [DateTime]::UtcNow.AddSeconds(20)
    while (-not (Test-Path -LiteralPath $sessionPath) -and -not $process.HasExited -and [DateTime]::UtcNow -lt $until) {
        Start-Sleep -Milliseconds 150
    }
    if (-not (Test-Path -LiteralPath $sessionPath)) {
        if (Test-Path "$portable\cache\launcher.log") { Get-Content -LiteralPath "$portable\cache\launcher.log" }
        throw 'Portable EXE did not start its server.'
    }
    $state = Get-Content -LiteralPath $sessionPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $headers = @{'X-LyricVMD-Token'=$state.token}
    $health = Invoke-WebRequest -UseBasicParsing -Uri ($state.url + '/api/health') -Headers $headers
    if ($health.StatusCode -ne 200) { throw 'Portable health endpoint did not return 200.' }
    $env:NLTK_DATA = Split-Path (Split-Path ((Get-Content -LiteralPath $Config -Raw -Encoding UTF8 |
        ConvertFrom-Json).models.cmudict))
    & "$portable\runtime\python.exe" -I -B -X utf8 -c @'
import sys
from pathlib import Path
import torch, torchaudio, demucs, pypinyin, pyopenjtalk, g2pk2, faster_whisper, soundfile, scipy
from languages import adapter
assert all(Path(p).is_relative_to(Path(sys.executable).parent.parent) for p in sys.path)
assert torch.version.cuda is None
for language, sample in (('cmn', '\u4f60\u597d'), ('jpn', '\u65e5\u672c\u8a9e'),
                         ('eng', 'hello'), ('kor', '\uc548\ub155')):
    assert adapter(language).units(sample)
print(sys.version, torch.__version__, 'four G2P adapters OK')
'@
    if ($LASTEXITCODE -ne 0) { throw 'A relocated dependency or G2P adapter failed.' }
    $tests = Join-Path (Split-Path $PSScriptRoot) 'test_app.py'
    & "$portable\runtime\python.exe" -I -B -X utf8 $tests
    if ($LASTEXITCODE -ne 0) { throw 'Portable API integration failed.' }
} finally {
    if ($state -and -not $process.HasExited) {
        Invoke-RestMethod -Uri ($state.url + '/api/shutdown') -Method POST -Headers $headers -ContentType 'application/json' -Body '{}' -TimeoutSec 10 | Out-Null
    }
    if (-not $process.WaitForExit(12000)) { throw 'The launcher failed to exit.' }
    if ($state -and (Get-Process -Id $state.pid -ErrorAction SilentlyContinue)) {
        throw 'The backend process is still present.'
    }
    if (Test-Path -LiteralPath $sessionPath) { throw 'A session descriptor remained after shutdown.' }
    if ($process.ExitCode -ne 0) { throw "Launcher exited with code $($process.ExitCode)." }
}
Write-Output "Portable ZIP passed after relocation to $portable"
