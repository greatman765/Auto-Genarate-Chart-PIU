@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Cap Nhat Code PumpChartGen Len GitHub

:: 1. Tim git trong PATH hoac tu GitHub Desktop
set "GIT_CMD=git"
where git >nul 2>nul
if errorlevel 1 (
    for /d %%D in ("%LOCALAPPDATA%\GitHubDesktop\app-*") do (
        if exist "%%D\resources\app\git\cmd\git.exe" set "GIT_CMD=%%D\resources\app\git\cmd\git.exe"
    )
    if not exist "%GIT_CMD%" if exist "C:\Program Files\Git\cmd\git.exe" set "GIT_CMD=C:\Program Files\Git\cmd\git.exe"
)

"%GIT_CMD%" --version >nul 2>nul
if errorlevel 1 (
    echo [LOI] Khong tim thay Git tren may tinh!
    echo Ban co the mo GitHub Desktop hoac cai Git for Windows.
    pause
    exit /b 1
)

:: 2. Khoi tao Git neu chua co
if not exist ".git" (
    echo Khoi tao Git repository lan dau cho PumpChartGen...
    "%GIT_CMD%" init
    "%GIT_CMD%" branch -M main
)

echo ========================================================
echo      CAP NHAT CODE PUMPCHARTGEN LEN GITHUB
echo ========================================================
echo.
echo [1/3] Trang thai file hien tai:
"%GIT_CMD%" status -s

echo.
set /p COMMIT_MSG="Nhap noi dung cap nhat (Enter = Update PumpChartGen): "
if "%COMMIT_MSG%"=="" set COMMIT_MSG=Update PumpChartGen

echo.
echo [2/3] Dang dong goi thay doi...
"%GIT_CMD%" add .
"%GIT_CMD%" reset -- assets/config/ai_keys.json assets/config/gemini_key.json 2>nul
"%GIT_CMD%" commit -m "%COMMIT_MSG%"

echo.
echo [3/3] Dang day len GitHub...
"%GIT_CMD%" remote -v | findstr /C:"origin" >nul
if errorlevel 1 (
    echo Chua co remote 'origin'. Hay dan URL repo GitHub cua ban:
    echo (Vi du: https://github.com/greatman765/PumpChartGen.git)
    set /p REMOTE_URL="GitHub URL: "
    if not "%REMOTE_URL%"=="" "%GIT_CMD%" remote add origin "%REMOTE_URL%"
)

"%GIT_CMD%" push -u origin main
if errorlevel 1 (
    echo.
    echo [CHU Y] Neu day len that bai, hay dam bao ban da tao repo tren GitHub va da dang nhap!
) else (
    echo.
    echo [THANH CONG] Da cap nhat toan bo code moi len GitHub!
)

pause
