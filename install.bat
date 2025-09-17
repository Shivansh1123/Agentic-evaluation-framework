@echo off
REM Agentic Evaluation Framework Installation Script for Windows

echo 🤖 Installing Agentic Evaluation Framework...

REM Check Python version
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Error: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher from https://python.org
    pause
    exit /b 1
)

echo ✅ Python found

REM Create virtual environment
echo 📦 Creating virtual environment...
python -m venv venv

REM Activate virtual environment
echo 🔧 Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo ⬆️ Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo 📚 Installing dependencies...
pip install -r requirements.txt

REM Download NLTK data
echo 📥 Downloading NLTK data...
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('vader_lexicon')"

REM Download spaCy model
echo 📥 Downloading spaCy model...
python -m spacy download en_core_web_sm

REM Create .env file if it doesn't exist
if not exist .env (
    echo 📝 Creating .env file...
    copy env_template.txt .env
    echo ⚠️ Please edit .env file and add your GEMINI_API_KEY
)

REM Create data directory
if not exist data\results mkdir data\results

echo ✅ Installation completed successfully!
echo.
echo 🚀 To start the application:
echo    venv\Scripts\activate.bat
echo    python run_app.py
echo.
echo 📝 Don't forget to:
echo    1. Edit .env file and add your GEMINI_API_KEY
echo    2. Visit http://localhost:8501 in your browser

pause
