# 🚀 Quick Start Guide

## Prerequisites
- Python 3.8 or higher
- 8GB+ RAM (recommended)
- Internet connection

## Installation

### Option 1: Automated Installation (Recommended)

**Linux/Mac:**
```bash
./install.sh
```

**Windows:**
```cmd
install.bat
```

### Option 2: Manual Installation

1. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download required models**
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('vader_lexicon')"
   python -m spacy download en_core_web_sm
   ```

4. **Set up API key**
   ```bash
   cp env_template.txt .env
   # Edit .env and add: GEMINI_API_KEY=your_key_here
   ```

## Running the Application

### Web Interface (Recommended)
```bash
python run_app.py
```
Then open http://localhost:8501 in your browser.

### Command Line Interface
```bash
# Single evaluation
python main.py --mode single --prompt "Test prompt" --response "Test response" --agent-id "test_agent"

# Batch evaluation
python main.py --mode batch --num-samples 100 --parallel
```

## Getting Your Gemini API Key

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Sign in with your Google account
3. Click "Create API Key"
4. Copy the key and add it to your `.env` file

## First Steps

1. **Start the web app**: `python run_app.py`
2. **Configure**: Add your Gemini API key in the sidebar
3. **Single Evaluation**: Test individual responses
4. **Batch Processing**: Evaluate multiple responses
5. **Analytics**: View comprehensive analysis
6. **Explainability**: Understand AI insights

## Troubleshooting

### Common Issues

**Import Error:**
```bash
# Make sure virtual environment is activated
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

**Missing Dependencies:**
```bash
pip install -r requirements.txt
```

**API Key Error:**
- Check that `.env` file exists
- Verify `GEMINI_API_KEY` is set correctly
- Ensure no extra spaces or quotes around the key

**Memory Issues:**
- Reduce batch size
- Use fewer workers: `--max-workers 2`
- Close other applications

### Getting Help

1. Check the main README.md
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Verify Python version (3.8+)

## Next Steps

- Explore the web interface tabs
- Try different evaluation modes
- Upload your own data for batch processing
- Review the explainability features
- Check out the analytics dashboard
