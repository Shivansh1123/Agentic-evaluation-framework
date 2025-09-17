# Agentic Evaluation Framework

A comprehensive framework for evaluating AI agents across multiple dimensions with support for large-scale batch processing and interpretable results.

## Quick Start

### 1. Installation

**Automated Installation (Recommended):**
```bash
# Linux/Mac
./install.sh

# Windows
install.bat
```

**Manual Installation:**
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up API key
```bash
cp env_template.txt .env
# Edit .env and add: GEMINI_API_KEY=your_key_here
```

### 3. Run the application
```bash
python run_app.py
```
Open http://localhost:8501 in your browser.

## What it does

The framework evaluates AI responses across four core dimensions:

- **Instruction Following (30%)**: Measures how well the response follows the given prompt requirements
- **Hallucination Detection (30%)**: Checks for factual accuracy and detects made-up information
- **Assumption Control (20%)**: Identifies unwarranted claims and overconfident statements
- **Coherence & Accuracy (20%)**: Evaluates logical flow, clarity, and overall response quality

## Key Features

### Web Interface
- **Interactive Dashboard**: User-friendly Streamlit web application
- **Real-time Evaluation**: Live progress tracking and instant results
- **File Upload**: Batch processing with custom data upload
- **Export Capabilities**: Download results in multiple formats (JSON, CSV, HTML)

### Evaluation Methods
- **Rule-based Evaluation**: Transparent, explainable scoring system
- **ML Judge Integration**: AI-powered assessment using Gemini 1.5 Flash
- **Hybrid Approach**: Combines rule-based and ML evaluation (60% rule + 40% ML)
- **Parallel Processing**: 4-8x faster evaluation for large datasets

### Advanced Analytics
- **Score Breakdowns**: Detailed dimension-wise analysis
- **Explainability**: AI-powered insights and improvement recommendations
- **Performance Metrics**: Comprehensive statistics and trends
- **Leaderboards**: Rank agents by performance

## Usage

### Web Application (Recommended)

1. **Start the application:**
   ```bash
   python run_app.py
   ```

2. **Open your browser** to http://localhost:8501

3. **Configure settings** in the sidebar:
   - Add your Gemini API key
   - Adjust evaluation parameters
   - Select evaluation mode

4. **Evaluate responses:**
   - **Single Evaluation**: Test individual responses
   - **Batch Processing**: Evaluate multiple responses with file upload
   - **Analytics**: View comprehensive performance analysis
   - **Explainability**: Understand AI insights and recommendations

### Command Line Interface

**Single Response Evaluation:**
```bash
python main.py --mode single --prompt "Test prompt" --response "Test response" --agent-id "agent_001"
```

**Batch Processing:**
```bash
python main.py --mode batch --num-samples 100 --parallel --max-workers 4
```

**With ML Judge:**
```bash
python main.py --mode single --prompt "Test prompt" --response "Test response" --use-llm-judges
```

### Python API

```python
from framework import AgenticEvaluationFramework

# Initialize framework
framework = AgenticEvaluationFramework(use_llm_judges=True)

# Single evaluation
result = framework.evaluate_single(
    prompt="Explain the benefits of renewable energy",
    response="Renewable energy offers environmental, economic, and energy independence benefits.",
    agent_id="renewable_expert"
)

print(f"Composite Score: {result['scores']['composite_score']:.3f}")

# Batch evaluation
responses = [
    {
        "agent_id": "agent_001",
        "prompt": "What is machine learning?",
        "response": "Machine learning is a subset of AI...",
        "metadata": {"model": "gpt-3.5-turbo"}
    }
]

batch_result = framework.evaluate_batch(responses, parallel=True)
```

## Getting Your Gemini API Key

1. **Visit Google AI Studio**: https://aistudio.google.com/app/apikey
2. **Sign in** with your Google account
3. **Click "Create API Key"**
4. **Copy the key** and add it to your `.env` file:
   ```
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

## Project Structure

```
agentic-evaluation-framework/
├── framework.py              # Main evaluation engine
├── streamlit_app.py          # Web interface
├── main.py                   # Command line tool
├── run_app.py               # Application launcher
├── requirements.txt         # Dependencies
├── install.sh              # Linux/Mac installer
├── install.bat             # Windows installer
├── env_template.txt        # Environment template
├── README.md               # This file
├── QUICKSTART.md           # Detailed setup guide
├── PROJECT_SUMMARY.md      # Project overview
├── configs/                # Configuration files
├── data/                   # Data storage
├── tests/                  # Test files
└── src/                    # Source code modules
    ├── core/               # Core data models
    ├── evaluators/         # Evaluation modules
    ├── analysis/           # Analytics and explainability
    ├── visualization/      # Dashboard generation
    ├── scoring/            # Scoring pipeline
    └── processing/         # Batch processing
```

## Configuration

### Environment Variables
Create a `.env` file with:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

### Configuration Files
- `configs/default_config.yaml`: Default evaluation parameters
- `configs/enhanced_config.yaml`: Enhanced configuration options

## Performance

### Evaluation Speed
- **Single Response**: 2-3 seconds
- **100 Responses**: 2-3 minutes (parallel processing)
- **1000 Responses**: 20-30 minutes (parallel processing)
- **10000 Responses**: 3-4 hours (parallel processing)

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 8GB+ recommended for large batches
- **CPU**: Multi-core recommended for parallel processing
- **Storage**: 2GB+ for dependencies and models


**A comprehensive, scalable, and interpretable solution for evaluating AI agents across multiple dimensions.**