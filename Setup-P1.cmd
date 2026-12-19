@echo off
setlocal
title P1 Studio - One-time setup
set "P1PY=C:\P1\.venv\Scripts\python.exe"
if not exist "%P1PY%" goto missing
cd /d "C:\P1" || goto missing
echo Setting up P1 Studio 6.2.0 in C:\P1. Keep this window open.
echo Checking the pinned launcher from shehzanmansuri7077-glitch/P1 on GitHub...
"%P1PY%" -I -B -c "from pathlib import Path; import hashlib,urllib.request,sys; root=Path('P1_App'); root.mkdir(exist_ok=True); root.resolve()==Path.cwd().resolve()/root or sys.exit('Unexpected P1_App folder.'); p=root/'launcher-v1.py'; new=not p.exists(); data=urllib.request.urlopen('https://raw.githubusercontent.com/shehzanmansuri7077-glitch/P1/6799e54739f36192a47985d9b5508dd6782caedb/launcher-v1.py',timeout=25).read(50000) if new else p.read_bytes(); hashlib.sha256(data).hexdigest()=='645e4838748f1194485f67e8f2e9b15f0b66f63912603825a6e9944356083e04' or sys.exit('Launcher check failed. No app was started.'); new and p.open('xb').write(data)"
if errorlevel 1 goto problem
if exist "P1_App\current.json" goto update
"%P1PY%" -I -B -u -X utf8 "C:\P1\P1_App\launcher-v1.py" --setup 6799e54739f36192a47985d9b5508dd6782caedb
if errorlevel 1 goto problem
exit /b 0
:update
"%P1PY%" -I -B -u -X utf8 "C:\P1\P1_App\launcher-v1.py" --update
if errorlevel 1 goto problem
exit /b 0
:missing
echo Could not find C:\P1\.venv\Scripts\python.exe. Check your P1 environment.
pause
exit /b 1
:problem
echo Check the message above. Setup needs GitHub access for the first download.
echo If P1 is already installed, use Start P1 Studio.cmd in C:\P1.
pause
exit /b 1
