@echo off
chcp 65001 >nul
setlocal

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
set "SCRIPT=%REPO_DIR%\local_workbench.py"

if not exist "%SCRIPT%" (
  echo 未找到工作台主程序：%SCRIPT%
  pause
  exit /b 1
)

cd /d "%REPO_DIR%"

where pyw >nul 2>&1
if %errorlevel%==0 (
  start "" /b pyw -3 "%SCRIPT%" --launcher
  exit /b 0
)

where py >nul 2>&1
if %errorlevel%==0 (
  py -3 "%SCRIPT%" --launcher
  exit /b %errorlevel%
)

where pythonw >nul 2>&1
if %errorlevel%==0 (
  start "" /b pythonw "%SCRIPT%" --launcher
  exit /b 0
)

python "%SCRIPT%" --launcher
if %errorlevel% neq 0 (
  echo.
  echo 启动 MiniMax H3 工作台失败，请确认本机已安装 Python 3.12 或 3.13。
  pause
  exit /b %errorlevel%
)
exit /b 0
