@echo off
if not defined SEMICART_VC_SETUP exit /b 1
call "%SEMICART_VC_SETUP%" >nul
if errorlevel 1 exit /b 1
set
