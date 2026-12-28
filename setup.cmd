@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "P=.venv\Scripts\python.exe"
node -e "process.exit(Number(process.versions.node.split('.')[0]) >= 22 ? 0 : 1)" >nul 2>nul || (
    echo PawMusic Studio requires Node.js 22 or newer on PATH. See STUDIO.md.
    exit /b 1
)
if /i "%~1"=="--check-node" exit /b 0
if defined PAWMUSIC_HOME (
    echo Unset PAWMUSIC_HOME and start from a clean checkout. See STUDIO.md.
    exit /b 1
)
if exist .runtime if not exist .runtime\.studio-distribution goto own
if exist .venv goto existing
where uv >nul 2>nul || (
    echo Install uv first: https://docs.astral.sh/uv/getting-started/installation/
    exit /b 1
)
uv venv --python 3.12.13 .venv || exit /b 1
type nul > .venv\.pawmusic-studio
:existing
if not exist .venv\.pawmusic-studio (
    echo Refusing to modify an existing environment. See STUDIO.md for manual setup.
    exit /b 1
)
"%P%" -B -c "import hashlib,pathlib,sys; m=pathlib.Path('.venv/.studio-wheels-installed'); sys.exit(0 if m.is_file() and m.read_text().strip()==hashlib.sha256(pathlib.Path('locks/studio-wheels.txt').read_bytes()).hexdigest() else 1)" && "%P%" -c "import ziglang" >nul 2>nul && goto prepared
uv pip install --python "%P%" --require-hashes --only-binary :all: -r locks\studio-wheels.txt || exit /b 1
"%P%" -B -c "import hashlib,pathlib; pathlib.Path('.venv/.studio-wheels-installed').write_text(hashlib.sha256(pathlib.Path('locks/studio-wheels.txt').read_bytes()).hexdigest())" || exit /b 1
:prepared
rem Studio starts Python with -B, so compiled libraries are only there if they are made here. Quick when current.
"%P%" -m compileall -q -j 0 .venv\Lib\site-packages >nul 2>nul
"%P%" -B Tools\paw.py studio install %*
exit /b %errorlevel%
:own
if not exist "%P%" set "P=python"
"%P%" -B Tools\paw.py studio install %*
exit /b %errorlevel%
