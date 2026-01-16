#!/usr/bin/env python3
"""
Test batch processing functionality
"""

import pandas as pd
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from main import StudentRiskPredictionApp

def test_batch_processing():
    # Test batch processing
    app = StudentRiskPredictionApp()
    df = pd.read_csv('test_batch.csv')

    print('Testing batch processing...')
    results = []

    for i, (_, student) in enumerate(df.iterrows()):
        try:
            student_dict = student.to_dict()
            prediction = app.predict_student_risk(student_dict)
            results.append({
                'student_id': prediction['student_id'],
                'prediction': prediction['prediction'],
                'risk_level': prediction['risk_level'],
                'pass_probability': prediction['probabilities'].get('Pass', 0),
                'fail_probability': prediction['probabilities'].get('Fail', 0),
                'probation_probability': prediction['probabilities'].get('Probation', 0)
            })
            print(f'Processed {prediction["student_id"]}: {prediction["prediction"]}')
        except Exception as e:
            print(f'Error processing {student_dict.get("student_id", f"Unknown_{i}")}: {e}')
            results.append({
                'student_id': student_dict.get('student_id', f'Unknown_{i}'),
                'prediction': 'Error',
                'risk_level': 'Unknown',
                'pass_probability': 0,
                'fail_probability': 0,
                'probation_probability': 0
            })

    print('\nResults:')
    for result in results:
        print(f'{result["student_id"]}: {result["prediction"]} ({result["risk_level"]})')

if __name__ == "__main__":
    test_batch_processing()

