@echo off
title 991 Lab - Ronaldo Goal Record Predictor
echo ========================================================
echo   991 Lab baslatiliyor...
echo   Tarayicida su adresi acin: http://127.0.0.1:8000
echo ========================================================
start "" "http://127.0.0.1:8000"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
