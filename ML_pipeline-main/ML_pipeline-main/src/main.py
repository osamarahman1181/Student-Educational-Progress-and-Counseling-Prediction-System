"""
Main application module for Student Risk Prediction System.
Orchestrates the entire ML pipeline following SOLID principles and university standards.
"""

import logging
import sys
import joblib
import pandas as pd
from typing import Dict, Any, Optional, List
from pathlib import Path

from .config import app_config
from .data_processor import create_data_processor
from .model_trainer import create_model_manager
from .utils.logging_utils import setup_logging
from .utils.reporting import ReportGenerator


class StudentRiskPredictionApp:
    """Main application class following Single Responsibility Principle."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.data_processor = create_data_processor()
        self.model_manager = create_model_manager()
        self.report_generator = ReportGenerator()

    def run_complete_pipeline(self, regenerate_data: bool = False,
                            tune_hyperparameters: bool = False) -> Dict[str, Any]:
        """Run the complete ML pipeline."""
        try:
            self.logger.info("Starting Student Risk Prediction Pipeline...")

            # Step 1: Data Processing
            self.logger.info("Step 1: Processing data...")
            df_processed = self.data_processor.process_data(regenerate=regenerate_data)

            # Step 2: Train-Test Split
            self.logger.info("Step 2: Preparing train-test split...")
            X_train, X_test, y_train, y_test = self.data_processor.prepare_train_test_split(df_processed)

            # Step 3: Train Models
            self.logger.info("Step 3: Training models...")
            trained_models = self.model_manager.train_all_models(X_train, y_train)

            # Step 4: Evaluate Models
            self.logger.info("Step 4: Evaluating models...")
            evaluations = self.model_manager.evaluate_all_models(
                trained_models, X_train, y_train, X_test, y_test
            )

            # Step 5: Select Best Model
            self.logger.info("Step 5: Selecting best model...")
            best_model_name, best_model, best_evaluation = self.model_manager.select_best_model(evaluations, trained_models)

            # Step 6: Save Best Model
            self.logger.info("Step 6: Saving best model...")
            self.model_manager.save_model(best_model, best_model_name, best_evaluation)

            # Step 7: Generate Reports
            self.logger.info("Step 7: Generating reports...")
            results_summary = {
                'best_model_name': best_model_name,
                'best_evaluation': best_evaluation,
                'all_evaluations': evaluations,
                'data_info': {
                    'total_samples': len(df_processed),
                    'train_samples': len(X_train),
                    'test_samples': len(X_test),
                    'features': list(X_train.columns)
                }
            }

            self.report_generator.generate_comprehensive_report(results_summary)

            self.logger.info("Pipeline completed successfully!")
            return results_summary

        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise

    def predict_student_risk(self, student_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict risk for a single student."""
        try:
            self.logger.info("Predicting student risk...")

            # Load the best model
            best_model_path = f"{app_config.model.model_dir}/student_risk_model.pkl"
            if not Path(best_model_path).exists():
                raise FileNotFoundError("No trained model found. Please run training pipeline first.")

            model = joblib.load(best_model_path)

            # Process input data
            df_input = pd.DataFrame([student_data])

            # Engineer features
            df_processed = self.data_processor.feature_engineer.create_features(df_input)

            # Encode categorical features
            df_encoded = self.data_processor.feature_engineer.encode_categorical_features(
                df_processed, app_config.features.categorical_features
            )

            # Select features
            feature_cols = app_config.features.numerical_features + app_config.features.categorical_features
            X = df_encoded[feature_cols]

            # Let the pipeline handle scaling internally
            prediction_encoded = model.predict(X)[0]
            prediction_proba = model.predict_proba(X)[0]

            # Decode prediction if using XGBoost (which has label encoder)
            if hasattr(model, '_label_encoder'):
                le = model._label_encoder
                try:
                    prediction = le.inverse_transform([prediction_encoded])[0]
                    # Create proper class probabilities mapping
                    class_probabilities = {
                        le.inverse_transform([i])[0]: prob
                        for i, prob in enumerate(prediction_proba)
                    }
                except ValueError:
                    # Fallback if inverse transform fails
                    prediction = f"Class_{prediction_encoded}"
                    class_probabilities = {f"Class_{i}": prob for i, prob in enumerate(prediction_proba)}
            else:
                # For other models, use the classes directly
                prediction = prediction_encoded
                class_probabilities = dict(zip(model.classes_, prediction_proba))

            result = {
                'student_id': student_data.get('student_id', 'Unknown'),
                'prediction': prediction,
                'probabilities': class_probabilities,
                'risk_level': self._calculate_risk_level(prediction, class_probabilities),
                'recommendations': self._generate_recommendations(prediction, student_data)
            }

            self.logger.info(f"Prediction completed for student {student_data.get('student_id', 'Unknown')}")
            return result

        except Exception as e:
            self.logger.error(f"Prediction failed: {str(e)}")
            raise

    def _calculate_risk_level(self, prediction: str, probabilities: Dict[str, float]) -> str:
        """Calculate risk level based on prediction and confidence."""
        if prediction == "Fail":
            return "High Risk"
        elif prediction == "Probation":
            fail_prob = probabilities.get("Fail", 0)
            if fail_prob > 0.3:
                return "Medium-High Risk"
            else:
                return "Medium Risk"
        else:  # Pass
            fail_prob = probabilities.get("Fail", 0)
            probation_prob = probabilities.get("Probation", 0)
            if fail_prob < 0.1 and probation_prob < 0.2:
                return "Low Risk"
            else:
                return "Low-Medium Risk"

    def _generate_recommendations(self, prediction: str, student_data: Dict[str, Any]) -> List[str]:
        """Generate personalized recommendations based on prediction and student data."""
        recommendations = []

        if prediction == "Fail":
            recommendations.extend([
                "Immediate academic intervention required",
                "Consider academic counseling services",
                "Review attendance and participation patterns",
                "Additional tutoring support recommended"
            ])

            if student_data.get('attendance_percentage', 0) < 75:
                recommendations.append("Focus on improving attendance - target 75%+")
            if student_data.get('previous_gpa', 0) < 2.5:
                recommendations.append("Academic performance improvement plan needed")
        elif prediction == "Probation":
            recommendations.extend([
                "Monitor academic progress closely",
                "Consider additional study support",
                "Regular check-ins with academic advisor recommended"
            ])

            if student_data.get('attendance_percentage', 0) < 80:
                recommendations.append("Maintain consistent attendance")
        else:  # Pass
            recommendations.extend([
                "Continue current academic practices",
                "Consider advanced coursework or research opportunities",
                "Maintain strong attendance and study habits"
            ])

        return recommendations


def main():
    """Main entry point for the application."""
    # Setup logging
    setup_logging()

    # Create application instance
    app = StudentRiskPredictionApp()

    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='Student Risk Prediction System')
    parser.add_argument('--regenerate-data', action='store_true',
                       help='Regenerate synthetic data')
    parser.add_argument('--tune-hyperparameters', action='store_true',
                       help='Perform hyperparameter tuning')
    parser.add_argument('--predict', type=str,
                       help='Predict for single student (provide student data as JSON string)')

    args = parser.parse_args()

    try:
        if args.predict:
            # Single prediction mode
            import json
            student_data = json.loads(args.predict)
            result = app.predict_student_risk(student_data)
            print("Prediction Result:")
            print(json.dumps(result, indent=2))
        else:
            # Full pipeline mode
            results = app.run_complete_pipeline(
                regenerate_data=args.regenerate_data,
                tune_hyperparameters=args.tune_hyperparameters
            )

            print("\n" + "="*60)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*60)
            print(f"Best Model: {results['best_model_name']}")
            print(".4f")
            print(f"Training Samples: {results['data_info']['train_samples']}")
            print(f"Test Samples: {results['data_info']['test_samples']}")
            print("\nReports generated in 'reports/' directory")
            print("Model saved in 'models/' directory")

    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.error(f"Application failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
