"""
Legacy training script - now uses the new modular architecture.
This file is kept for backward compatibility.
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.main import StudentRiskPredictionApp
from src.utils.logging_utils import setup_logging

def main():
    """Run the training pipeline using the new architecture."""
    setup_logging()
    app = StudentRiskPredictionApp()

    print("🚀 Starting Student Risk Prediction Training Pipeline...")
    print("=" * 60)

    try:
        results = app.run_complete_pipeline(regenerate_data=True)

        print("\n" + "=" * 60)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Best Model: {results['best_model_name']}")
        print(".4f")
        print("Model saved to: models/student_risk_model.pkl"
        print("Reports generated in: reports/"
        print("\nTo start the Streamlit app, run: streamlit run src/app.py"

    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()


