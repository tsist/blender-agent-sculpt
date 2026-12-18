#requires -Version 7.0
# Stand-alone sculpt distribution. Keep the Blender and JSON paths as separate argv entries.
$ErrorActionPreference = 'Stop'
$pythonExe = $null
if ($env:BLENDER_EXE -and [IO.Path]::IsPathFullyQualified($env:BLENDER_EXE)) {
    $candidate = Join-Path ([IO.Path]::GetDirectoryName($env:BLENDER_EXE)) '5.3/python/bin/python.exe'
    if ([IO.File]::Exists($candidate)) { $pythonExe = $candidate }
}
if (!$pythonExe) { $pythonExe = (Get-Command python.exe -CommandType Application | Select-Object -First 1).Source }
& $pythonExe -B -I -X utf8 (Join-Path $PSScriptRoot 'tools/blenderctl/cli.py') @args
exit $LASTEXITCODE
