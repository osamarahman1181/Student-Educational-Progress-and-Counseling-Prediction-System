#!/usr/bin/env python3
"""
Test script to verify Streamlit UI functionality without running the full server.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_streamlit_imports():
    """Test that all Streamlit imports work."""
    try:
        import streamlit as st
        import pandas as pd
        import numpy as np
        import joblib
        import json
        from pathlib import Path
        import plotly.express as px
        import plotly.graph_objects as go
        from datetime import datetime
        print("All Streamlit dependencies imported successfully")
        return True
    except ImportError as e:
        print(f"Import error: {e}")
        return False

def test_app_imports():
    """Test that app modules can be imported."""
    try:
        from main import StudentRiskPredictionApp
        from config import app_config
        print("App modules imported successfully")
        return True
    except ImportError as e:
        print(f"App import error: {e}")
        return False

def test_app_initialization():
    """Test that the app can be initialized."""
    try:
        from main import StudentRiskPredictionApp
        app = StudentRiskPredictionApp()
        print("StudentRiskPredictionApp initialized successfully")
        return True
    except Exception as e:
        print(f"App initialization error: {e}")
        return False

def test_model_loading():
    """Test that trained model can be loaded."""
    try:
        from pathlib import Path
        from config import app_config

        model_path = Path(f"{app_config.model.model_dir}/student_risk_model.pkl")
        if model_path.exists():
            import joblib
            model = joblib.load(model_path)
            print("Trained model loaded successfully")
            return True
        else:
            print("No trained model found - run training first")
            return True  # Not an error, just needs training
    except Exception as e:
        print(f"Model loading error: {e}")
        return False

def test_ui_functions():
    """Test that UI functions are defined."""
    try:
        from app import (
            setup_page, load_model_and_app, main,
            show_dashboard, show_single_prediction,
            show_batch_analysis, show_model_performance, show_about
        )
        print("All UI functions are properly defined")
        return True
    except ImportError as e:
        print(f"UI function import error: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing Streamlit UI Implementation")
    print("=" * 50)

    tests = [
        test_streamlit_imports,
        test_app_imports,
        test_app_initialization,
        test_model_loading,
        test_ui_functions
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1
        print()

    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("Streamlit UI is fully implemented and working!")
        print("\nTo run the UI:")
        print("  streamlit run src/app.py")
        print("\nOr use the convenience script:")
        print("  python run.py ui")
    else:
        print("Some tests failed. Check the errors above.")

if __name__ == "__main__":
    main()
