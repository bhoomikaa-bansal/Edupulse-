@echo off
echo Starting EduPulse ML Pipeline...

echo [1/4] Running Data Ingestion...
.\.venv\Scripts\python src\data_ingestion.py

echo [2/4] Running Feature Engineering...
.\.venv\Scripts\python src\feature_engineering.py

echo [3/4] Running Model Training...
.\.venv\Scripts\python src\model_training.py

echo [4/4] Running XAI Analysis...
.\.venv\Scripts\python src\xai_analysis.py

echo Pipeline Execution Complete!
pause
