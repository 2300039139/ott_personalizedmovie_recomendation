@echo off
echo ================================================
echo OTT Review Intelligence - Quick Start
echo ================================================
echo.

REM Check if .env exists
if not exist .env (
    echo Error: .env file not found!
    echo Please copy .env.example to .env and add your TMDB API key
    pause
    exit /b 1
)

echo Select an option:
echo 1. Install Dependencies
echo 2. Create Admin User
echo 3. Start Backend
echo 4. Start Frontend
echo 5. Start Both (Backend + Frontend)
echo 6. Exit
echo.

set /p choice="Enter your choice (1-6): "

if "%choice%"=="1" goto install
if "%choice%"=="2" goto create_admin
if "%choice%"=="3" goto start_backend
if "%choice%"=="4" goto start_frontend
if "%choice%"=="5" goto start_both
if "%choice%"=="6" goto end

:install
echo.
echo Installing Backend Dependencies...
cd backend
pip install -r requirements.txt
cd ..
echo.
echo Installing Frontend Dependencies...
cd frontend
pip install -r requirements.txt
cd ..
echo.
echo Installation Complete!
pause
goto end

:create_admin
echo.
echo Creating Admin User...
python create_admin.py
pause
goto end

:start_backend
echo.
echo Starting Backend Server...
echo Backend will be available at: http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo.
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
goto end

:start_frontend
echo.
echo Starting Frontend...
echo Frontend will be available at: http://localhost:8501
echo.
cd frontend
streamlit run app.py
goto end

:start_both
echo.
echo Starting Backend in new window...
start cmd /k "cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
timeout /t 3 /nobreak
echo.
echo Starting Frontend...
cd frontend
streamlit run app.py
goto end

:end
echo.
echo Goodbye!
