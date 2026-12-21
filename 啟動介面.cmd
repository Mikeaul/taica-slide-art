@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo 找不到專案虛擬環境。請參考 README.md 安裝 Python 與套件。
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app.py --browser
pause
