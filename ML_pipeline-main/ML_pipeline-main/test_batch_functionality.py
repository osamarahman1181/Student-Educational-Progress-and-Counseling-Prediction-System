#!/usr/bin/env python3
"""
Test batch analysis functionality with session management improvements
"""

import pandas as pd
import sys
import os

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.main import StudentRiskPredictionApp

def test_batch_analysis():
    """Test batch analysis with improved error handling and session management."""
    try:
        app = StudentRiskPredictionApp()
        df = pd.read_csv('batch_test_students.csv')

        print('Testing batch analysis with session management improvements...')
        results = []
        processed_count = 0
        error_count = 0

        # Test with first 20 students for comprehensive testing
        for i, (_, student) in enumerate(df.head(20).iterrows()):
            try:
                student_dict = student.to_dict()

                # Ensure numeric columns are properly typed (mimicking Streamlit processing)
                numeric_cols = ['attendance_percentage', 'quiz_1', 'quiz_2', 'quiz_3',
                              'assignment_1', 'assignment_2', 'midterm_marks', 'previous_gpa', 'semester']

                for col in numeric_cols:
                    if col in student_dict:
                        try:
                            student_dict[col] = float(student_dict[col]) if '.' in str(student_dict[col]) else int(student_dict[col])
                        except (ValueError, TypeError):
                            # Use reasonable defaults
                            defaults = {
                                'attendance_percentage': 75.0,
                                'quiz_1': 7, 'quiz_2': 7, 'quiz_3': 7,
                                'assignment_1': 10, 'assignment_2': 10,
                                'midterm_marks': 25,
                                'previous_gpa': 2.5,
                                'semester': 3
                            }
                            student_dict[col] = defaults.get(col, 0)

                prediction = app.predict_student_risk(student_dict)
                results.append({
                    'student_id': prediction['student_id'],
                    'prediction': prediction['prediction'],
                    'risk_level': prediction['risk_level'],
                    'pass_probability': prediction['probabilities'].get('Pass', 0),
                    'fail_probability': prediction['probabilities'].get('Fail', 0),
                    'probation_probability': prediction['probabilities'].get('Probation', 0)
                })
                print(f'[SUCCESS] {prediction["student_id"]:15} -> {prediction["prediction"]:9} ({prediction["risk_level"]})')
                processed_count += 1

            except Exception as e:
                print(f'[ERROR] {student_dict.get("student_id", f"Unknown_{i}"):15} -> Error: {str(e)}')
                results.append({
                    'student_id': student_dict.get('student_id', f'Unknown_{i}'),
                    'prediction': 'Error',
                    'risk_level': 'Unknown',
                    'pass_probability': 0,
                    'fail_probability': 0,
                    'probation_probability': 0
                })
                error_count += 1

        print(f'\n=== Session Management Test Summary ===')
        print(f'   [SUCCESS] Successfully processed: {processed_count} students')
        print(f'   [ERROR] Errors encountered: {error_count} students')

        # Validate results
        results_df = pd.DataFrame(results)

        # Check for varied predictions
        unique_predictions = set(r['prediction'] for r in results if r['prediction'] != 'Error')
        if len(unique_predictions) >= 2:
            print('   [SUCCESS] Model produces varied predictions!')
        else:
            print('   [ISSUE] Model produces same prediction for all inputs')

        # Check risk level distribution
        risk_levels = results_df['risk_level'].value_counts()
        print(f'   [INFO] Risk Level Distribution: {dict(risk_levels)}')

        # Calculate pass rate
        valid_results = results_df[results_df['prediction'] != 'Error']
        if len(valid_results) > 0:
            pass_rate = (valid_results['prediction'] == 'Pass').mean() * 100
            print('.1f')

        # Save detailed results for analysis
        results_df.to_csv('batch_analysis_test_results.csv', index=False)
        print('   [SAVE] Detailed results saved to batch_analysis_test_results.csv')

        print('\n=== Test Result: PASSED ===' if error_count == 0 else f'\n=== Test Result: COMPLETED with {error_count} errors ===')

    except FileNotFoundError:
        print("[ERROR] Test CSV file 'batch_test_students.csv' not found.")
        print("   Please ensure the test data file exists in the project root.")
    except Exception as e:
        print(f"[ERROR] Test failed with unexpected error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    test_batch_analysis()

