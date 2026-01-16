"""
Unit tests for data processing components.
Tests data validation, feature engineering, and preprocessing.
"""

import unittest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch

from ..data_processor import (
    DataValidator, DataGenerator, FeatureEngineer,
    StudentDataGenerator, DataProcessor
)


class TestDataValidator(unittest.TestCase):
    """Test data validation functionality."""

    def setUp(self):
        self.validator = DataValidator()

    def test_validate_data_structure_success(self):
        """Test successful data structure validation."""
        df = pd.DataFrame({
            'student_id': ['IU-1001', 'IU-1002'],
            'attendance_percentage': [85.0, 90.0],
            'final_result': ['Pass', 'Fail']
        })
        required_columns = ['student_id', 'attendance_percentage', 'final_result']

        result = self.validator.validate_data_structure(df, required_columns)
        self.assertTrue(result)

    def test_validate_data_structure_missing_columns(self):
        """Test data structure validation with missing columns."""
        df = pd.DataFrame({
            'student_id': ['IU-1001', 'IU-1002'],
            'attendance_percentage': [85.0, 90.0]
        })
        required_columns = ['student_id', 'attendance_percentage', 'final_result']

        with self.assertRaises(ValueError) as context:
            self.validator.validate_data_structure(df, required_columns)

        self.assertIn("Missing required columns", str(context.exception))

    def test_validate_data_quality(self):
        """Test data quality assessment."""
        df = pd.DataFrame({
            'student_id': ['IU-1001', 'IU-1002', None],
            'attendance_percentage': [85.0, 90.0, np.nan],
            'quiz_1': [8, 7, 6]
        })

        quality_report = self.validator.validate_data_quality(df)

        self.assertEqual(quality_report['total_rows'], 3)
        self.assertEqual(quality_report['total_columns'], 3)
        self.assertEqual(quality_report['missing_values']['attendance_percentage'], 1)


class TestStudentDataGenerator(unittest.TestCase):
    """Test synthetic data generation."""

    def setUp(self):
        self.generator = StudentDataGenerator()

    def test_generate_data_structure(self):
        """Test that generated data has correct structure."""
        df = self.generator.generate_data(10)

        expected_columns = [
            'student_id', 'program', 'semester', 'attendance_percentage',
            'quiz_1', 'quiz_2', 'quiz_3', 'assignment_1', 'assignment_2',
            'midterm_marks', 'previous_gpa', 'final_result'
        ]

        self.assertEqual(len(df), 10)
        for col in expected_columns:
            self.assertIn(col, df.columns)

    def test_generate_data_value_ranges(self):
        """Test that generated data has reasonable value ranges."""
        df = self.generator.generate_data(100)

        # Check attendance range
        self.assertTrue(df['attendance_percentage'].min() >= 45)
        self.assertTrue(df['attendance_percentage'].max() <= 98)

        # Check GPA range
        self.assertTrue(df['previous_gpa'].min() >= 1.2)
        self.assertTrue(df['previous_gpa'].max() <= 4.0)

        # Check quiz scores
        for col in ['quiz_1', 'quiz_2', 'quiz_3']:
            self.assertTrue(df[col].min() >= 0)
            self.assertTrue(df[col].max() <= 10)

    def test_determine_final_result_logic(self):
        """Test the final result determination logic."""
        # Should pass
        result = self.generator._determine_final_result(80, 3.5, 75)
        self.assertEqual(result, "Pass")

        # Should be probation
        result = self.generator._determine_final_result(70, 2.5, 55)
        self.assertEqual(result, "Probation")

        # Should fail
        result = self.generator._determine_final_result(50, 1.8, 30)
        self.assertEqual(result, "Fail")


class TestFeatureEngineer(unittest.TestCase):
    """Test feature engineering functionality."""

    def setUp(self):
        self.engineer = FeatureEngineer()

    def test_create_features(self):
        """Test feature creation."""
        df = pd.DataFrame({
            'quiz_1': [8, 7, 6],
            'quiz_2': [9, 8, 7],
            'quiz_3': [7, 8, 9],
            'assignment_1': [12, 13, 11],
            'assignment_2': [14, 12, 15],
            'midterm_marks': [35, 32, 38],
            'attendance_percentage': [85, 90, 88],
            'previous_gpa': [3.5, 3.2, 3.8]
        })

        df_engineered = self.engineer.create_features(df)

        # Check new features exist
        expected_new_features = [
            'total_quiz_score', 'average_quiz_score', 'total_assignment_score',
            'total_internal_marks', 'attendance_category', 'gpa_category',
            'high_risk_indicator'
        ]

        for feature in expected_new_features:
            self.assertIn(feature, df_engineered.columns)

        # Check calculations
        self.assertEqual(df_engineered['total_quiz_score'].iloc[0], 24)  # 8+9+7
        self.assertEqual(df_engineered['total_assignment_score'].iloc[0], 26)  # 12+14
        self.assertEqual(df_engineered['total_internal_marks'].iloc[0], 85)  # 24+26+35

    def test_encode_categorical_features(self):
        """Test categorical feature encoding."""
        df = pd.DataFrame({
            'program': ['BS-AI', 'BS-CS', 'BS-AI'],
            'attendance_category': ['Good', 'Excellent', 'Good']
        })

        df_encoded = self.engineer.encode_categorical_features(df, ['program', 'attendance_category'])

        # Check that encoders were created
        self.assertIn('program', self.engineer.label_encoders)
        self.assertIn('attendance_category', self.engineer.label_encoders)

        # Check encoding values
        self.assertEqual(len(df_encoded['program'].unique()), len(df['program'].unique()))


class TestDataProcessor(unittest.TestCase):
    """Test the main data processor."""

    def setUp(self):
        self.mock_generator = MagicMock()
        self.mock_engineer = MagicMock()
        self.processor = DataProcessor(self.mock_generator, self.mock_engineer)

    @patch('src.data_processor.DataProcessor._data_exists')
    @patch('src.data_processor.DataProcessor._load_data')
    def test_process_data_existing(self, mock_load, mock_exists):
        """Test processing existing data."""
        mock_exists.return_value = True
        mock_df = pd.DataFrame({'col1': [1, 2, 3]})
        mock_load.return_value = mock_df
        self.mock_engineer.create_features.return_value = mock_df

        result = self.processor.process_data()

        mock_exists.assert_called_once()
        mock_load.assert_called_once()
        self.mock_engineer.create_features.assert_called_once_with(mock_df)
        self.assertEqual(result, mock_df)

    @patch('src.data_processor.DataProcessor._data_exists')
    @patch('src.data_processor.DataProcessor._save_data')
    def test_process_data_regenerate(self, mock_save, mock_exists):
        """Test regenerating data."""
        mock_exists.return_value = False
        mock_df = pd.DataFrame({'col1': [1, 2, 3]})
        self.mock_generator.generate_data.return_value = mock_df
        self.mock_engineer.create_features.return_value = mock_df

        result = self.processor.process_data(regenerate=True)

        mock_exists.assert_called_once()
        self.mock_generator.generate_data.assert_called_once()
        mock_save.assert_called_once_with(mock_df)
        self.assertEqual(result, mock_df)


if __name__ == '__main__':
    unittest.main()


