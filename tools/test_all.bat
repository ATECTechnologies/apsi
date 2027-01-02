@echo off
rem Runs Apsi's tests (tools\run_tests.py): every logical processor but two busy (10 on a Ryzen 5 5500: one core and
rem two threads stay free), the GPU tests afterwards with the card to themselves, the time of every test kept.
rem   tools\test_all.bat                  the full tier (up to about 22,000 tests)
rem   tools\test_all.bat --tier main      about 2,500 tests
rem   tools\test_all.bat --tier all       every generated case (about 50,000)
rem   tools\test_all.bat -k collide       only the tests whose names match
rem The results: test_results\summary.txt (send that file), results.json, logs\FILE.txt.
setlocal
cd /d "%~dp0\.."
set PYTHONIOENCODING=utf-8
python -m pip install -q -e . pytest >nul 2>&1
python tools\run_tests.py %*
set RC=%ERRORLEVEL%
endlocal & exit /b %RC%
