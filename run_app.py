#!/usr/bin/env python3
"""
Launcher script for the Agentic Evaluation Framework Streamlit app
"""
import subprocess
import sys
import os

def main():
    """Launch the Streamlit app"""
    print("🚀 Starting Agentic Evaluation Framework Streamlit App...")
    print("📱 The app will open in your default web browser")
    print("🔗 If it doesn't open automatically, go to: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the app")
    print("-" * 60)
    
    try:
        # Run streamlit app
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except Exception as e:
        print(f"❌ Error starting app: {e}")
        print("💡 Make sure you have installed the requirements:")
        print("   pip install -r requirements_streamlit.txt")

if __name__ == "__main__":
    main()
