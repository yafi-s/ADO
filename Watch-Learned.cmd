@echo off
rem Plays the recorded drive of the learned two-network driver in the browser.
rem It serves this folder to this computer only and needs Python 3.12, nothing else.
setlocal
pushd "%~dp0" || exit /b 1
if not exist "web\media\learned-drive-348\replay.json.gz" (
    echo The recording is missing from web\media\learned-drive-348. Extract the whole ZIP first.
    popd
    exit /b 1
)
where py >nul 2>nul
if errorlevel 1 (
    echo Python 3.12 was not found. Install it from python.org and run this launcher again.
    popd
    exit /b 1
)
echo The learned driver's recorded drive is opening at http://127.0.0.1:8765/web/
echo Press Ctrl+C in this window to stop.
start "" "http://127.0.0.1:8765/web/"
py -3.12 -m http.server 8765 --bind 127.0.0.1
set "ado_result=%errorlevel%"
popd
exit /b %ado_result%
