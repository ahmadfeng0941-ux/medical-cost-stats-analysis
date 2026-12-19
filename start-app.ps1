$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

& py -3.12 --version
if ($LASTEXITCODE -ne 0) {
    Write-Error 'Python 3.12 was not found. Install Python 3.12, then run this script again.'
    exit 1
}

if (-not (Test-Path '.venv312\Scripts\python.exe')) {
    & py -3.12 -m venv .venv312
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.12 virtual environment.' }
}

$Python = Join-Path $ProjectRoot '.venv312\Scripts\python.exe'
& $Python -m pip install -r requirements-app.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not install the Streamlit app dependencies.' }
& $Python -m streamlit run app.py
exit $LASTEXITCODE
