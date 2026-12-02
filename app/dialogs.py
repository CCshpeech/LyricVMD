"""Native Windows file and folder pickers invoked by authenticated button clicks."""

import os
from pathlib import Path
import subprocess

from app.jobs import HIDDEN

SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.ShowInTaskbar = $false
$owner.Opacity = 0
$owner.Show()
try {
    if ($env:LYRICVMD_DIALOG -eq 'folder') {
        $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
        $dialog.SelectedPath = $env:LYRICVMD_INITIAL
    } elseif ($env:LYRICVMD_DIALOG -eq 'save') {
        $dialog = New-Object System.Windows.Forms.SaveFileDialog
        $dialog.Filter = 'VMD (*.vmd)|*.vmd'
        $dialog.FileName = $env:LYRICVMD_INITIAL
        $dialog.DefaultExt = 'vmd'
        $dialog.OverwritePrompt = $true
    } else {
        $dialog = New-Object System.Windows.Forms.OpenFileDialog
        $dialog.Filter = $env:LYRICVMD_FILTER
        $dialog.CheckFileExists = $true
    }
    if ($dialog.ShowDialog($owner) -eq 'OK') {
        if ($env:LYRICVMD_DIALOG -eq 'folder') { $dialog.SelectedPath } else { $dialog.FileName }
    }
    $dialog.Dispose()
} finally {
    $owner.Dispose()
}
"""


def pick(kind, initial="", file_filter="All files (*.*)|*.*"):
    if os.name != "nt":
        raise ValueError("Enter a local path on this platform")
    env = {**os.environ, "LYRICVMD_DIALOG": kind, "LYRICVMD_INITIAL": initial, "LYRICVMD_FILTER": file_filter}
    executable = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run([executable, "-NoLogo", "-NoProfile", "-STA", "-Command", SCRIPT],
                            env=env, encoding="utf-8", errors="replace", capture_output=True,
                            timeout=300, creationflags=HIDDEN, check=True)
    return result.stdout.strip() or None
