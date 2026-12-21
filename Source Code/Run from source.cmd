@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Use the interpreter and assets from this version of the Windows release.
for %%I in ("%~dp0..") do set "SCREENING_LAUNCH_DIR=%%~fI"
set "RELEASE=%SCREENING_LAUNCH_DIR%\Video Screening.exe"
set "HOME_APP=%LOCALAPPDATA%\CapstoneScreening"
set "BUNDLE=%HOME_APP%\app\4bccf84076cdaf79"
set "PYTHONHOME="
set "PYTHONPATH="
set "VIRTUAL_ENV="
if not exist "%RELEASE%" (
    echo Keep the Source Code folder next to Video Screening.exe. Extract the full ZIP first.
    goto :failed
)
start "" /wait "%RELEASE%" --prepare-only
if errorlevel 1 goto :failed
if not exist "%BUNDLE%\runtime\python.exe" goto :failed
if not exist "%BUNDLE%\app\models\clip.npz" goto :failed
set "PATH=%BUNDLE%\runtime;%BUNDLE%\runtime\DLLs;%SystemRoot%\System32;%SystemRoot%"
set "SCREENING_REFERENCE_DATA=%BUNDLE%\app\data"
set "SCREENING_DEVICE=cpu"
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HOME=%HOME_APP%\cache\huggingface"
set "YOLO_OFFLINE=true"
set "YOLO_AUTOINSTALL=false"
set "YOLO_CONFIG_DIR=%HOME_APP%\cache\yolo"
set "MPLCONFIGDIR=%HOME_APP%\cache\matplotlib"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
set "OPENBLAS_NUM_THREADS=4"
"%BUNDLE%\runtime\python.exe" -s -B "%~dp0app\app.py" --model "%BUNDLE%\app\models\clip.npz" %*
if errorlevel 1 goto :failed
exit /b 0

:failed
echo Could not start the source version. Check the matching executable and available disk space.
pause
exit /b 1
