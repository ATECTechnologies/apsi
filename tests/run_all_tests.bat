@echo off
rem Every test of Apsi in one run: the test suite (about 1,050 tests) and 10,000 generated programs that must print
rem the same with `apsi run` and with a native build (tests\test_mass_diff.py). Tests that need something this
rem machine lacks (a GPU, Linux, a C compiler) are skipped and listed at the end.
rem   tests\run_all_tests.bat                 everything
rem   tests\run_all_tests.bat -k collide      only the tests whose names match (any pytest option works)
rem   set APSI_MASS_CASES=1000                 fewer generated programs
rem The report: tests\results\summary.txt (the last lines of the run) and tests\results\junit.xml.
setlocal
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
set PYTHONPATH=%CD%;%PYTHONPATH%
set APSI_MASS_TESTS=1
where python >nul 2>&1
if errorlevel 1 (
    echo Python 3.11 or newer is needed to run the tests: https://www.python.org/downloads/
    exit /b 2
)
python -c "import pytest" >nul 2>&1
if errorlevel 1 (
    echo Installing pytest ...
    python -m pip install --quiet pytest
)
if not exist tests\results mkdir tests\results
echo Running every test (this takes a while; the generated programs alone are 20 native builds) ...
python -m pytest tests -q -rfEs -p no:cacheprovider --junitxml=tests\results\junit.xml %* > tests\results\run.txt 2>&1
set RC=%ERRORLEVEL%
powershell -NoProfile -Command "Get-Content tests\results\run.txt -Tail 60" > tests\results\summary.txt
type tests\results\summary.txt
echo.
if %RC%==0 (echo ALL PASSED) else (echo SOME TESTS FAILED: see tests\results\run.txt)
exit /b %RC%
