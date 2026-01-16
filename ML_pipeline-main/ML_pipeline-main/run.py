#!/usr/bin/env python3
"""
Convenience script to run the Student Risk Prediction System.
Provides easy access to training, prediction, and UI modes.
"""

import argparse
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.main import StudentRiskPredictionApp
from src.utils.logging_utils import setup_logging


def run_training_pipeline(args):
    """Run the complete training pipeline."""
    print("Starting Student Risk Prediction Training Pipeline...")
    print("=" * 60)

    app = StudentRiskPredictionApp()

    try:
        results = app.run_complete_pipeline(
            regenerate_data=args.regenerate_data,
            tune_hyperparameters=args.tune_hyperparameters
        )

        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Best Model: {results['best_model_name']}")
        print(".4f")
        print("Model saved to: models/student_risk_model.pkl")
        print("Reports generated in: reports/")

        if args.launch_ui:
            print("\nLaunching Streamlit UI...")
            launch_streamlit_ui()

    except Exception as e:
        print(f"\nTraining failed: {str(e)}")
        sys.exit(1)


def run_single_prediction(args):
    """Run single student prediction."""
    print("Running Single Student Prediction...")

    app = StudentRiskPredictionApp()

    # Example student data - in real usage, this would come from args or file
    student_data = {
        'student_id': args.student_id or 'IU-TEST',
        'program': args.program or 'BS-AI',
        'semester': args.semester or 3,
        'attendance_percentage': args.attendance or 85.0,
        'quiz_1': args.quiz1 or 8,
        'quiz_2': args.quiz2 or 7,
        'quiz_3': args.quiz3 or 9,
        'assignment_1': args.assignment1 or 12,
        'assignment_2': args.assignment2 or 14,
        'midterm_marks': args.midterm or 35,
        'previous_gpa': args.gpa or 3.5
    }

    try:
        result = app.predict_student_risk(student_data)

        print("\n" + "=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)
        print(f"Student ID: {result['student_id']}")
        print(f"Predicted Outcome: {result['prediction']}")
        print(f"Risk Level: {result['risk_level']}")
        print("\nProbability Distribution:")
        for outcome, prob in result['probabilities'].items():
            print(".1%")
        print("\nRecommendations:")
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"{i}. {rec}")

    except Exception as e:
        print(f"Prediction failed: {str(e)}")
        sys.exit(1)


def launch_streamlit_ui():
    """Launch the Streamlit UI."""
    print("Starting Streamlit UI...")
    try:
        import subprocess
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            "app_launcher.py", "--server.headless", "true"
        ])
    except KeyboardInterrupt:
        print("\nStreamlit UI stopped")
    except Exception as e:
        print(f"Failed to start Streamlit UI: {str(e)}")


def run_tests(args):
    """Run the test suite."""
    print("Running Test Suite...")
    try:
        import subprocess
        result = subprocess.run([
            sys.executable, "-m", "pytest",
            "src/tests/", "-v", "--tb=short"
        ], capture_output=args.quiet, text=True)

        if result.returncode == 0:
            print("All tests passed!")
        else:
            print("Some tests failed!")
            if not args.quiet:
                print(result.stdout)
                print(result.stderr)
            sys.exit(1)

    except Exception as e:
        print(f"Test execution failed: {str(e)}")
        sys.exit(1)


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Student Risk Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete training pipeline
  python run.py train

  # Run training with data regeneration
  python run.py train --regenerate-data --launch-ui

  # Single prediction with custom data
  python run.py predict --student-id IU-1001 --attendance 90 --gpa 3.8

  # Launch Streamlit UI
  python run.py ui

  # Run tests
  python run.py test
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Training command
    train_parser = subparsers.add_parser('train', help='Run training pipeline')
    train_parser.add_argument('--regenerate-data', action='store_true',
                             help='Regenerate synthetic training data')
    train_parser.add_argument('--tune-hyperparameters', action='store_true',
                             help='Perform hyperparameter tuning')
    train_parser.add_argument('--launch-ui', action='store_true',
                             help='Launch Streamlit UI after training')

    # Prediction command
    predict_parser = subparsers.add_parser('predict', help='Single student prediction')
    predict_parser.add_argument('--student-id', help='Student ID')
    predict_parser.add_argument('--program', choices=['BS-AI', 'BS-CS', 'BS-SE', 'BS-DS'],
                               help='Student program')
    predict_parser.add_argument('--semester', type=int, choices=range(1, 9),
                               help='Current semester')
    predict_parser.add_argument('--attendance', type=float,
                               help='Attendance percentage')
    predict_parser.add_argument('--quiz1', type=int, choices=range(0, 11),
                               help='Quiz 1 score')
    predict_parser.add_argument('--quiz2', type=int, choices=range(0, 11),
                               help='Quiz 2 score')
    predict_parser.add_argument('--quiz3', type=int, choices=range(0, 11),
                               help='Quiz 3 score')
    predict_parser.add_argument('--assignment1', type=int, choices=range(0, 16),
                               help='Assignment 1 score')
    predict_parser.add_argument('--assignment2', type=int, choices=range(0, 16),
                               help='Assignment 2 score')
    predict_parser.add_argument('--midterm', type=int, choices=range(0, 41),
                               help='Midterm marks')
    predict_parser.add_argument('--gpa', type=float,
                               help='Previous GPA')

    # UI command
    ui_parser = subparsers.add_parser('ui', help='Launch Streamlit UI')

    # Test command
    test_parser = subparsers.add_parser('test', help='Run test suite')
    test_parser.add_argument('--quiet', action='store_true',
                           help='Suppress test output')

    args = parser.parse_args()

    # Setup logging
    setup_logging()

    # Execute commands
    if args.command == 'train':
        run_training_pipeline(args)
    elif args.command == 'predict':
        run_single_prediction(args)
    elif args.command == 'ui':
        launch_streamlit_ui()
    elif args.command == 'test':
        run_tests(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
