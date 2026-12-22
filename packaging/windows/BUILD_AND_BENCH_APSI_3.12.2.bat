@echo off
rem BUILD_AND_BENCH_APSI_3.12.2.bat - the one file to run on the owner's PC (put it in Downloads, double-click it).
rem Default (build + every test, the tests several at a time):
rem   1 tidy Downloads (only the Apsi 3.12.2 work folders it made itself)   2 download dev/3.12.2
rem   3 setup.ps1 -Installer -SkipTests   4 smoke test (apsi run, apsi run --python and a native build print the same)
rem   5 the installer into apsi-3.12.2-windows\   6 every test: tests/run_all.py (the 3.12.2 list, every test file,
rem     native programs, ANX (one program built for Windows, Linux and macOS), every example on both engines,
rem     stress, the servers under load, security, every Python 3.11-3.14 installed (py launcher), the card);
rem     the speed stage is left for "bench"
rem   At the end: the verdict (PASS / FAIL counts and every FAIL line) on screen and in apsi-3.12.2-work\LOG.txt
rem "BUILD_AND_BENCH_APSI_3.12.2.bat bench" only measures: the GPU bench in turns 2.6.6 -> 3.12.2 -> 2.6.6 (needs
rem   main = 2.6.6, downloaded then) and the native speed stage. It never rebuilds and never deletes the installer.
rem It asks for administrator rights itself, so the fans and the power limit hold the card's temperature in the bench.
setlocal EnableExtensions EnableDelayedExpansion
set "MODE=%~1"

set "APSI_BAT=%~f0"
net session >nul 2>&1
if errorlevel 1 (
  echo Asking for administrator rights ^(the GPU bench holds the card's temperature with the fans and power limit^)...
  rem an empty -ArgumentList is an error in PowerShell: pass it only for "bench"
  if defined MODE (
    powershell -NoProfile -Command "Start-Process -FilePath $env:APSI_BAT -ArgumentList '%MODE%' -Verb RunAs"
  ) else (
    powershell -NoProfile -Command "Start-Process -FilePath $env:APSI_BAT -Verb RunAs"
  )
  if errorlevel 1 ( echo Could not get administrator rights: answer Yes in the Windows prompt and run it again.& pause )
  exit /b
)

set "DL=%~dp0"
if "%DL:~-1%"=="\" set "DL=%DL:~0,-1%"
set "WORK=%DL%\apsi-3.12.2-work"
set "WIN=%DL%\apsi-3.12.2-windows"
set "SRC=%WORK%\source"
set "OLD=%WORK%\apsi-2.6.6"
set "LOG=%WORK%\LOG.txt"
set "BENCH=%WORK%\bench"
rem the work folder of the earlier name becomes this one (its .venv and downloads are kept)
if not exist "%WORK%" if exist "%DL%\apsi-3.07.2-work" ren "%DL%\apsi-3.07.2-work" "apsi-3.12.2-work"
if not exist "%WIN%" if exist "%DL%\apsi-3.07.2-windows" ren "%DL%\apsi-3.07.2-windows" "apsi-3.12.2-windows"
if not exist "%WORK%" mkdir "%WORK%"
if not exist "%WIN%" mkdir "%WIN%"
if not exist "%BENCH%" mkdir "%BENCH%"

if /i "%MODE%"=="bench" goto bench
echo Apsi 3.12.2 build and bench - %DATE% %TIME% > "%LOG%"

rem ---------------------------------------------------------------- 1 tidy (only what this script makes)
call :step "1 tidy Downloads"
for %%F in ("%DL%\BUILD_AND_BENCH_APSI_2.6.6.bat" "%DL%\UPDATE_APSI_SITE_2.6.6_FINAL.bat" "%DL%\BUILD_AND_BENCH_APSI_3.07.2.bat") do if exist %%F del /q %%F
if exist "%SRC%" rmdir /s /q "%SRC%"
if exist "%OLD%" rmdir /s /q "%OLD%"
if exist "%WORK%\tests" rmdir /s /q "%WORK%\tests"
del /q "%WORK%\*.zip" 2>nul

rem ---------------------------------------------------------------- 2 download dev/3.12.2
call :step "2 download dev/3.12.2 from GitHub"
call :fetch "dev/3.12.2" "%SRC%" || goto failed

rem ---------------------------------------------------------------- 3 setup with the installer
call :step "3 setup.ps1 -Installer -SkipTests"
pushd "%SRC%"
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 -Installer -SkipTests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo setup.ps1 -Installer failed ^(Node.js or NSIS missing?^): Apsi without the installer, the tests still run>> "%LOG%"
  powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 -SkipTests >> "%LOG%" 2>&1 || (popd & goto failed)
)
set "PY=%SRC%\.venv\Scripts\python.exe"
popd

rem ---------------------------------------------------------------- 4 smoke test
call :step "4 smoke test: apsi run, apsi run --python and a native build print the same; check_release"
pushd "%WORK%"
> smoke.apsi echo let (a, b) = (1, 2)
>> smoke.apsi echo print("hello", a + b, [x * x for x in range(4)])
"%PY%" -m apsi run --python smoke.apsi > smoke_host.txt 2>> "%LOG%"
set "APSI_BUILD_WAIT=600"
"%PY%" -m apsi run smoke.apsi > smoke_own.txt 2>> "%LOG%"
set "APSI_BUILD_WAIT="
"%PY%" -m apsi build --native smoke.apsi -o smoke_bin >> "%LOG%" 2>&1
smoke_bin\smoke.exe > smoke_native.txt 2>> "%LOG%"
fc /b smoke_host.txt smoke_own.txt >nul || (echo smoke: apsi run printed something else than --python>> "%LOG%" & popd & goto failed)
fc /b smoke_host.txt smoke_native.txt >nul && (echo smoke: the same output>> "%LOG%") || (echo smoke: DIFFERENT output>> "%LOG%" & popd & goto failed)
popd
for %%I in ("%SRC%\dist\ApsiSetup-3.12.2-x64.exe") do if exist %%I "%PY%" "%SRC%\tools\check_release.py" %%I >> "%LOG%" 2>&1

rem ---------------------------------------------------------------- 5 the installer
call :step "5 the installer into apsi-3.12.2-windows"
copy /y "%SRC%\dist\ApsiSetup-3.12.2-x64.exe" "%WIN%\" >> "%LOG%" 2>&1
copy /y "%SRC%\dist\*.vsix" "%WIN%\" >nul 2>&1

rem ---------------------------------------------------------------- 6 every test, several at a time
call :step "6 every test (tests/run_all.py: the 3.12.2 list, test files, native, ANX, examples, stress, servers, security, Pythons, card)"
echo   (a few hours: every line also goes to %WORK%\tests\SUMMARY.txt as it happens)
"%PY%" "%SRC%\tests\run_all.py" --out "%WORK%\tests" --skip speed >> "%LOG%" 2>&1
copy /y "%WORK%\tests\HANDOFF_CHECK.txt" "%WORK%\" >nul 2>&1
call :step "verdict"
findstr /b /c:"TOTAL" "%WORK%\tests\SUMMARY.txt" >> "%LOG%"
findstr /b /c:"FAIL" "%WORK%\tests\SUMMARY.txt" >> "%LOG%"
echo.
findstr /b /c:"TOTAL" "%WORK%\tests\SUMMARY.txt"
findstr /b /c:"FAIL" "%WORK%\tests\SUMMARY.txt"
echo.
echo Done. Everything is in %LOG%  (each test's own log: %WORK%\tests\logs)
echo The installer is in %WIN%
pause
exit /b 0

:bench
if not defined PY set "PY=%SRC%\.venv\Scripts\python.exe"
if not exist "%PY%" ( echo No build yet: run the bat once without "bench".& pause & exit /b 1 )
echo Apsi 3.12.2 bench - %DATE% %TIME% >> "%LOG%"
if not exist "%OLD%" ( call :step "download main (2.6.6) for the bench" & call :fetch "main" "%OLD%" || goto failed )
call :step "8 GPU bench in turns 2.6.6 -> 3.12.2 -> 2.6.6 (2 whole epochs each, the same Python)"
nvidia-smi >> "%LOG%" 2>&1
call :bench_one "2.6.6" "%OLD%" a
timeout /t 20 /nobreak >nul
call :bench_one "3.12.2" "%SRC%" b
timeout /t 20 /nobreak >nul
call :bench_one "2.6.6" "%OLD%" c
findstr /c:"hold the temperature" "%BENCH%\*.log" >nul || echo WARNING: no "fans ... hold the temperature" line: these bench runs are not valid>> "%LOG%"

call :step "9 native speed (ANX programs against apsi run --python: loops, calls, text, objects, tensors, matmul / gemv)"
"%PY%" "%SRC%\tests\run_all.py" --only speed --out "%WORK%\speed" >> "%LOG%" 2>&1
type "%WORK%\speed\SUMMARY.txt" >> "%LOG%" 2>nul

call :step "done"
echo.
echo Done. Everything is in %LOG%
echo The installer is in %WIN%
pause
exit /b 0

:failed
echo FAILED - see %LOG%>> "%LOG%"
echo FAILED - see %LOG%
pause
exit /b 1

rem ---------------------------------------------------------------- helpers
:step
echo.
echo == %~1
echo.>> "%LOG%"
echo == %~1  [%TIME%]>> "%LOG%"
exit /b 0

:fetch
rem %1 branch, %2 folder: the branch's zip from GitHub, unpacked into the folder
set "Z=%WORK%\%~nx2.zip"
powershell -NoProfile -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing 'https://github.com/ATECTechnologies/apsi/archive/refs/heads/%~1.zip' -OutFile '%Z%'" >> "%LOG%" 2>&1 || exit /b 1
powershell -NoProfile -Command "$t = Join-Path '%WORK%' 'unz'; Remove-Item -Recurse -Force $t -ErrorAction SilentlyContinue; Expand-Archive -Force '%Z%' $t; Move-Item (Get-ChildItem $t | Select-Object -First 1).FullName '%~2'; Remove-Item -Recurse -Force $t" >> "%LOG%" 2>&1 || exit /b 1
del /q "%Z%"
exit /b 0

:bench_one
rem %1 version, %2 source folder, %3 turn: whole 2-epoch trainings (127M and 10.9M, apsi\gpu_epochs.py of 3.12.2) with that version's trainer and the same Python
echo -- %~1 (turn %~3)>> "%LOG%"
set "PYTHONPATH=%~2"
"%PY%" -c "import runpy,sys; sys.argv=['gpu_epochs','127m']; runpy.run_path(r'%SRC%\apsi\gpu_epochs.py', run_name='__main__')" > "%BENCH%\%~1-%~3-127m.log" 2>&1
type "%BENCH%\%~1-%~3-127m.log" >> "%LOG%"
timeout /t 20 /nobreak >nul
"%PY%" -c "import runpy,sys; sys.argv=['gpu_epochs','11m']; runpy.run_path(r'%SRC%\apsi\gpu_epochs.py', run_name='__main__')" > "%BENCH%\%~1-%~3-11m.log" 2>&1
type "%BENCH%\%~1-%~3-11m.log" >> "%LOG%"
set "PYTHONPATH="
exit /b 0
