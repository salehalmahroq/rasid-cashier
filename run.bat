@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo جاري تشغيل راصد الكاشير الذكي...
python app.py 8080
pause
