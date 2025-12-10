@echo off
echo Starting Groundnut Leaf Disease Detection Webapp...
echo.
echo The app will open in your default web browser at http://localhost:8501 or 8502
echo Press Ctrl+C to stop the app when you're done.
echo.
echo Using Python module syntax to avoid PATH issues...
python -m streamlit run app.py
pause
