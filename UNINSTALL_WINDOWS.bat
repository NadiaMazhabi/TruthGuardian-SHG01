@echo off
setlocal
cd /d "%~dp0"
if not exist ".tg-install-version" exit /b 1
echo This removes the shortcut and archives the entire installed folder, including your models and settings.
choice /m "Close Truth Guardian before continuing. Archive this installation"
if errorlevel 2 exit /b 0
set "TG_INSTALL_ROOT=%CD%"
cd /d "%LOCALAPPDATA%"
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; $p=$env:TG_INSTALL_ROOT; $version=(Get-Content -Raw -LiteralPath (Join-Path $p '.tg-install-version')).Trim(); if($version -notin @('10.23','10.24','11.0','12.0')){throw 'Version mismatch'}; $dest=$p+'.backup-'+(Get-Date -Format yyyyMMddHHmmss); Move-Item -LiteralPath $p -Destination $dest; $lnk=Join-Path ([Environment]::GetFolderPath('Programs')) ('Truth Guardian '+$version+'.lnk'); if(Test-Path $lnk){Remove-Item -LiteralPath $lnk}; Write-Host ('Saved installation: '+$dest)"
pause
