@echo off
echo ========================================
echo Starting TransDocs Translation Server
echo ========================================
cd /d "%~dp0"
python transdoc_app.py
pause



