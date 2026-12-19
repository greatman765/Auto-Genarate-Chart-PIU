@echo off
title Auto Generate Chart PIU
cd /d "%~dp0"
echo Dang khoi dong Auto Generate Chart PIU...
python app.py
if errorlevel 1 (
    echo.
    echo [LOI] Co van de xay ra khi chay chuong trinh.
    pause
)
