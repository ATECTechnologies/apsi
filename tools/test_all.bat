@echo off
rem Runs every Apsi test once and keeps the whole log in test_results.txt (next to this repository's README).
rem Tests that need something this PC does not have (a Vulkan driver, Xvfb, an NVIDIA card ...) are skipped, not failed.
setlocal
cd /d "%~dp0\.."
python -m pip install -q -e . pytest >nul 2>&1
echo Running all tests (this takes a while) ...
python -m pytest tests -q -p no:cacheprovider -rfE --durations=15 > test_results.txt 2>&1
set RC=%ERRORLEVEL%
echo.
echo ---- summary (the full log is in test_results.txt) ----
powershell -NoProfile -Command "Get-Content test_results.txt -Tail 40"
if %RC%==0 (echo ALL PASSED) else (echo SOME TESTS FAILED: send test_results.txt)
endlocal & exit /b %RC%
