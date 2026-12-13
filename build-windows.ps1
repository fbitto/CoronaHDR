param([string]$OutputDirectory = 'dist')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$dest = Join-Path $OutputDirectory 'CoronaHDR'
if (Test-Path -LiteralPath $dest) { throw 'Choose an empty -OutputDirectory for a clean build' }
New-Item -ItemType Directory -Force artifacts | Out-Null
if (!$env:UV_PYTHON_INSTALL_DIR) { $env:UV_PYTHON_INSTALL_DIR = "$PWD\artifacts\python" }
$env:UV_LINK_MODE = 'copy'
$version = (Get-Content .python-version -Raw).Trim()
uv python install $version --no-bin
if ($LASTEXITCODE) { throw 'Python installation failed' }
$python = uv python find --managed-python --system $version
if (!$python -or $python -notmatch 'windows-x86_64') { throw 'Expected managed Windows x64 Python' }
uv export --locked --no-dev --no-emit-project --managed-python -o artifacts/requirements.txt | Out-Null
if ($LASTEXITCODE) { throw 'Export failed' }
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item -LiteralPath (Split-Path $python) -Destination "$dest\runtime" -Recurse
uv pip install --python $python --target "$dest\runtime\Lib\site-packages" -r artifacts/requirements.txt --no-deps . --compile-bytecode
if ($LASTEXITCODE) { throw 'Build failed' }
Copy-Item LICENSE,NOTICE.md,README.md $dest
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /platform:x64 "/out:$dest\CoronaHDR.exe" CoronaHDR.cs
if ($LASTEXITCODE) { throw 'Launcher failed' }
