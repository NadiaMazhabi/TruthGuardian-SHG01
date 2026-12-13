@echo off
setlocal
cd /d "%~dp0"
call BUILD_WINDOWS_PORTABLE.bat
if errorlevel 1 exit /b 1
set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (
 echo Install Inno Setup 6 on the developer PC only.
 exit /b 1
)
"%ISCC%" tools\installer.iss
if errorlevel 1 exit /b 1
echo Offline CORE installer built; verify on a clean Windows x64 VM before release.
exit /b 0
