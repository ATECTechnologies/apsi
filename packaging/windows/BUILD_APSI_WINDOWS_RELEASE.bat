@echo off
chcp 65001 >nul
rem Apsi 3.07.2: build the Windows release in one go. Press once and leave it running (about 15-30 minutes).
rem   1. the newest source of branch dev/3.07.2, downloaded fresh into apsi-3.07.2-build\
rem   2. Node.js 20+ is needed for the setup wizard: when it is missing it is installed with winget
rem   3. setup.ps1 -Installer: a private Python environment, the VS Code extension, the payload (Python 3.12, numpy,
rem      llvmlite, the C toolchain for native programs, Apsi), a check of the payload, the setup wizard
rem   4. a smoke test of what was built: apsi version, apsi run, and a native program built with the bundled toolchain
rem   5. the files to publish in apsi-3.07.2-release\ with SHA256SUMS.txt
rem Log of everything: apsi-3.07.2-release\BUILD_LOG.txt
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "SRC=%~dp0apsi-3.07.2-build"
set "REL=%~dp0apsi-3.07.2-release"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if exist "%REL%" rmdir /s /q "%REL%" 2>nul
if not exist "%REL%" mkdir "%REL%"
set "LOG=%REL%\BUILD_LOG.txt"
echo Apsi 3.07.2 Windows build, %DATE% %TIME% > "%LOG%"

echo [1/5] downloading the newest Apsi 3.07.2 source from GitHub ...
if exist "%SRC%" rmdir /s /q "%SRC%"
set "ZIP=%TEMP%\apsi-266build.zip"
if exist "%ZIP%" del /q "%ZIP%"
curl.exe -L --fail --retry 3 --connect-timeout 20 -o "%ZIP%" "https://github.com/ATECTechnologies/apsi/archive/refs/heads/dev/3.07.2.zip" >> "%LOG%" 2>&1
if not exist "%ZIP%" powershell -NoProfile -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing 'https://github.com/ATECTechnologies/apsi/archive/refs/heads/dev/3.07.2.zip' -OutFile $env:ZIP" >> "%LOG%" 2>&1
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; $t=Join-Path $env:TEMP 'apsi-266build-x'; if (Test-Path $t) { Remove-Item -Recurse -Force $t }; Expand-Archive $env:ZIP $t; Move-Item (Get-ChildItem $t | Select-Object -First 1).FullName $env:SRC; Remove-Item $env:ZIP" >> "%LOG%" 2>&1
if not exist "%SRC%\setup.ps1" ( echo FAIL: download - see %LOG% & goto :fail )
for /f "delims=" %%C in ('powershell -NoProfile -Command "(Invoke-RestMethod -UseBasicParsing https://api.github.com/repos/ATECTechnologies/apsi/commits/dev/3.07.2).sha.Substring(0,7)" 2^>nul') do set "COMMIT=%%C"
echo       commit !COMMIT!
echo commit !COMMIT! >> "%LOG%"

echo [2/5] checking Python 3.12+ and Node.js 20+ ...
set "BASEPY="
for %%C in ("py -3.12" "py -3.13" "py -3" "python") do if not defined BASEPY ( %%~C -c "import sys;sys.exit(0 if sys.version_info>=(3,12) else 1)" 2>nul && set "BASEPY=%%~C" )
if not defined BASEPY ( echo FAIL: Python 3.12+ not found - install it: winget install Python.Python.3.12 & goto :fail )
where node >nul 2>&1
if errorlevel 1 (
  echo       Node.js is missing: installing it with winget ...
  winget install --id OpenJS.NodeJS.LTS -e --silent --accept-package-agreements --accept-source-agreements >> "%LOG%" 2>&1
  set "PATH=!PATH!;!ProgramFiles!\nodejs"
)
where node >nul 2>&1 || ( echo FAIL: Node.js could not be installed - install it: winget install OpenJS.NodeJS.LTS, then run this again & goto :fail )
for /f "delims=" %%N in ('node --version') do echo       node %%N

echo [3/5] building: environment, VS Code extension, payload, setup wizard (15-30 minutes) ...
cd /d "%SRC%"
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 -Installer -SkipTests >> "%LOG%" 2>&1
if not exist "%SRC%\installer\release\ApsiSetup-3.07.2-x64.exe" ( echo FAIL: the build stopped - the end of %LOG% says why & goto :fail )
echo       built installer\release\ApsiSetup-3.07.2-x64.exe

echo [4/5] smoke test of the payload ...
set "PPY=%SRC%\installer\payload\runtime\python\python.exe"
set "SMOKE=%REL%\smoke"
mkdir "%SMOKE%" 2>nul
"%PPY%" -I -m apsi version >> "%LOG%" 2>&1 || ( echo FAIL: apsi version & goto :fail )
"%PPY%" -I -m apsi run "%SRC%\examples\01_hello.apsi" > "%SMOKE%\run.txt" 2>&1 || ( echo FAIL: apsi run - see %SMOKE%\run.txt & goto :fail )
"%PPY%" -I -m apsi build --native "%SRC%\examples\01_hello.apsi" -o "%SMOKE%" --name hello >> "%LOG%" 2>&1 || ( echo FAIL: native build with the bundled toolchain & goto :fail )
"%SMOKE%\hello.exe" > "%SMOKE%\native.txt" 2>&1 || ( echo FAIL: the native program did not run & goto :fail )
powershell -NoProfile -Command "if (((Get-Content '%SMOKE%\run.txt') -join [char]10) -ne ((Get-Content '%SMOKE%\native.txt') -join [char]10)) { exit 1 }" || ( echo FAIL: native output differs from apsi run & goto :fail )
"%PPY%" -I "%SRC%\tools\check_release.py" "%SRC%\installer\payload" >> "%LOG%" 2>&1 || ( echo FAIL: release check & goto :fail )
echo       apsi run and the native program print the same; release check passed

echo [5/5] collecting the release files ...
copy /y "%SRC%\installer\release\ApsiSetup-3.07.2-x64.exe" "%REL%\" >nul
if exist "%SRC%\dist\apsi-language-3.07.2.vsix" copy /y "%SRC%\dist\apsi-language-3.07.2.vsix" "%REL%\" >nul
powershell -NoProfile -Command "Get-ChildItem '%REL%' -File | Where-Object { $_.Extension -in '.exe','.vsix' } | ForEach-Object { '{0}  {1}' -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name } | Set-Content -Encoding ascii '%REL%\SHA256SUMS.txt'"
rmdir /s /q "%SMOKE%" 2>nul
echo.
echo Done (commit !COMMIT!): %REL%
dir /b "%REL%"
echo.
pause
exit /b 0

:fail
echo.
echo The build did not finish. Send %LOG% back.
pause
exit /b 1
