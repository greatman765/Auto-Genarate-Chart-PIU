@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Dong Goi Auto Generate Chart PIU (.exe)

echo ========================================================
echo      DONG GOI AUTO GENERATE CHART PIU THANH FILE .EXE
echo ========================================================
echo.

python -m PyInstaller --version >nul 2>nul
if errorlevel 1 (
    echo [1/3] Dang cai dat PyInstaller...
    python -m pip install --default-timeout=120 pyinstaller
    if errorlevel 1 (
        echo [LOI] Khong cai duoc PyInstaller!
        pause
        exit /b 1
    )
)

echo [2/3] Dang dong goi ung dung (mat khoang 2-3 phut)...
python -m PyInstaller --noconfirm AutoGenerateChartPIU.spec
if errorlevel 1 (
    echo [LOI] Dong goi that bai!
    pause
    exit /b 1
)

echo [3/3] Dang tao huong dan su dung va nen thanh file .zip...
python package_release.py
if errorlevel 1 (
    echo [LOI] Tao file zip that bai!
    pause
    exit /b 1
)

echo.
echo [THANH CONG] Ban dong goi san sang tai:
echo   - Thu muc chay truc tiep: dist\AutoGenerateChartPIU\AutoGenerateChartPIU.exe
echo   - File nen de chia se:    dist\AutoGenerateChartPIU_Windows.zip
echo.
pause
