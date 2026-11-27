param(
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [string]$Python
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $projectPython = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $projectPython -PathType Leaf) {
        $Python = (Resolve-Path -LiteralPath $projectPython).Path
    } else {
        $Python = (Get-Command python -ErrorAction Stop).Source
    }
}
if (Test-Path -LiteralPath $OutputDirectory) {
    throw 'Choose a fresh output directory. The archived records are read only.'
}
$dest = [System.IO.Path]::GetFullPath($OutputDirectory)
[void][System.IO.Directory]::CreateDirectory($dest)
$runDir = Join-Path $dest 'run'
$scoreDir = Join-Path $dest 'score'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $Python -B (Join-Path $PSScriptRoot 'run_case.py') baseline --out $runDir
if ($LASTEXITCODE -ne 0) { throw 'Complete baseline validation stopped.' }
& $Python -B (Join-Path $PSScriptRoot 'run_case.py') intervene --out $runDir
if ($LASTEXITCODE -ne 0) { throw 'Counterfactual or prediction sealing stopped.' }
& $Python -B (Join-Path $PSScriptRoot 'score_case.py') --run $runDir --key (Join-Path $PSScriptRoot 'score\truth.csv') --destination $scoreDir
if ($LASTEXITCODE -ne 0) { throw 'Post-seal scoring stopped.' }
& $Python -B (Join-Path $PSScriptRoot 'verify_case.py') --run $runDir --scores $scoreDir
if ($LASTEXITCODE -ne 0) { throw 'Independent verification stopped.' }
