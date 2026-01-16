#!/usr/bin/env python3
"""
Launcher script for the Student Risk Prediction System Streamlit UI.
This script properly handles the package imports for Docker deployment.
"""

import sys
import os
from pathlib import Path

# Add the current directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

# Import and run the Streamlit app
from src.app import main

if __name__ == "__main__":
    main()

