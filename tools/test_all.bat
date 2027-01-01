@echo off
rem Runs every Apsi test once and keeps the whole log in test_results.txt (next to this repository's README):
rem the test suite and 10,000 generated programs that must print the same with `apsi run` and with a native build
rem (tests\test_mass_diff.py; set APSI_MASS_CASES=1000 for fewer, APSI_MASS_TESTS=0 for none).
rem Tests that need something this PC does not have (a Vulkan driver, Xvfb, an NVIDIA card ...) are skipped, not failed.
rem   tools\test_all.bat                  everything
rem   tools\test_all.bat -k collide       only the tests whose names match (any pytest option works)
rem Five test files run at once (APSI_TEST_WORKERS, default 5; 1 for one at a time): pytest-xdist, whole files per
rem worker, so a file's shared builds (the case matrix's batches) are made once.
setlocal
cd /d "%~dp0\.."
set PYTHONIOENCODING=utf-8
if not defined APSI_MASS_TESTS set APSI_MASS_TESTS=1
if not defined APSI_TEST_WORKERS set APSI_TEST_WORKERS=5
python -m pip install -q -e . pytest pytest-xdist >nul 2>&1
set XDIST=-n %APSI_TEST_WORKERS% --dist loadfile
if "%APSI_TEST_WORKERS%"=="1" set XDIST=
echo Running all tests (this takes a while; the generated programs alone are 20 native builds) ...
python -m pytest tests -q -p no:cacheprovider %XDIST% -rfE --durations=15 --junitxml=test_results.xml %* > test_results.txt 2>&1
set RC=%ERRORLEVEL%
echo.
echo ---- summary (the full log is in test_results.txt) ----
powershell -NoProfile -Command "Get-Content test_results.txt -Tail 40"
if %RC%==0 (echo ALL PASSED) else (echo SOME TESTS FAILED: send test_results.txt)
endlocal & exit /b %RC%
