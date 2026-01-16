"""
Data processing module for Student Risk Prediction System.
Follows SOLID principles with proper separation of concerns.
"""

import pandas as pd
import numpy as np
import random
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging

from .config import app_config

logger = logging.getLogger(__name__)


class DataValidator:
    """Data validation utilities following Single Responsibility Principle."""

    @staticmethod
    def validate_data_structure(df: pd.DataFrame, required_columns: List[str]) -> bool:
        """Validate that DataFrame has required columns."""
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        return True

    @staticmethod
    def validate_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
        """Perform comprehensive data quality checks."""
        quality_report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'data_types': df.dtypes.to_dict()
        }

        # Check for outliers in numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        outliers = {}
        for col in numerical_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outlier_count = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
            outliers[col] = outlier_count

        quality_report['outliers'] = outliers
        return quality_report


class DataGenerator(ABC):
    """Abstract base class for data generators."""

    @abstractmethod
    def generate_data(self, num_samples: int) -> pd.DataFrame:
        """Generate synthetic data."""
        pass


class StudentDataGenerator(DataGenerator):
    """Concrete implementation for student data generation."""

    def __init__(self):
        random.seed(app_config.data.random_state)
        np.random.seed(app_config.data.random_state)

    def generate_data(self, num_samples: int) -> pd.DataFrame:
        """Generate synthetic student performance data."""
        logger.info(f"Generating {num_samples} student records...")

        rows = []
        programs = app_config.data.programs

        for i in range(num_samples):
            # Generate academic features
            attendance = round(random.uniform(45, 98), 2)
            gpa = round(random.uniform(1.2, 4.0), 2)

            # Generate assessment scores
            quizzes = [random.randint(0, 10) for _ in range(3)]
            assignments = [random.randint(3, 15) for _ in range(2)]
            midterm = random.randint(8, 40)

            # Calculate internal assessment score
            internal_score = sum(quizzes) + sum(assignments) + midterm

            # Determine final result based on university criteria
            result = self._determine_final_result(attendance, gpa, internal_score)

            student_record = {
                'student_id': f"IU-{1000+i}",
                'program': random.choice(programs),
                'semester': random.randint(1, 8),
                'attendance_percentage': attendance,
                'quiz_1': quizzes[0],
                'quiz_2': quizzes[1],
                'quiz_3': quizzes[2],
                'assignment_1': assignments[0],
                'assignment_2': assignments[1],
                'midterm_marks': midterm,
                'previous_gpa': gpa,
                'final_result': result
            }

            rows.append(student_record)

        df = pd.DataFrame(rows)
        logger.info(f"Generated {len(df)} student records successfully")
        return df

    def _determine_final_result(self, attendance: float, gpa: float, internal_score: int) -> str:
        """Determine final result based on academic performance criteria."""
        if attendance >= 75 and gpa >= 3.0 and internal_score >= 70:
            return "Pass"
        elif attendance >= 60 and gpa >= 2.2 and internal_score >= 50:
            return "Probation"
        else:
            return "Fail"


class FeatureEngineer:
    """Feature engineering utilities following Single Responsibility Principle."""

    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features for better model performance."""
        logger.info("Creating engineered features...")

        df_engineered = df.copy()

        # Create aggregate features
        df_engineered['total_quiz_score'] = df_engineered[['quiz_1', 'quiz_2', 'quiz_3']].sum(axis=1)
        df_engineered['average_quiz_score'] = df_engineered[['quiz_1', 'quiz_2', 'quiz_3']].mean(axis=1)
        df_engineered['total_assignment_score'] = df_engineered[['assignment_1', 'assignment_2']].sum(axis=1)
        df_engineered['total_internal_marks'] = df_engineered['total_quiz_score'] + df_engineered['total_assignment_score'] + df_engineered['midterm_marks']

        # Create performance indicators
        df_engineered['attendance_category'] = pd.cut(df_engineered['attendance_percentage'],
                                                    bins=[0, 60, 75, 85, 100],
                                                    labels=['Poor', 'Below_Average', 'Good', 'Excellent'])

        df_engineered['gpa_category'] = pd.cut(df_engineered['previous_gpa'],
                                             bins=[0, 2.0, 2.5, 3.0, 4.0],
                                             labels=['Low', 'Below_Average', 'Good', 'Excellent'])

        # Create risk indicators
        df_engineered['high_risk_indicator'] = (
            (df_engineered['attendance_percentage'] < 60) |
            (df_engineered['previous_gpa'] < 2.0) |
            (df_engineered['total_internal_marks'] < 40)
        ).astype(int)

        logger.info(f"Created {len(df_engineered.columns) - len(df.columns)} new features")
        return df_engineered

    def encode_categorical_features(self, df: pd.DataFrame, categorical_features: List[str]) -> pd.DataFrame:
        """Encode categorical features using label encoding with unknown category handling."""
        df_encoded = df.copy()

        for feature in categorical_features:
            if feature in df_encoded.columns:
                if feature not in self.label_encoders:
                    self.label_encoders[feature] = LabelEncoder()
                    df_encoded[feature] = self.label_encoders[feature].fit_transform(df_encoded[feature])
                else:
                    # Handle unknown categories gracefully
                    encoder = self.label_encoders[feature]
                    try:
                        df_encoded[feature] = encoder.transform(df_encoded[feature])
                    except ValueError as e:
                        if "y contains previously unseen labels" in str(e):
                            # Handle unknown categories by assigning them the most common class
                            known_classes = set(encoder.classes_)
                            df_encoded[feature] = df_encoded[feature].apply(
                                lambda x: x if x in known_classes else encoder.classes_[0]
                            )
                            df_encoded[feature] = encoder.transform(df_encoded[feature])
                        else:
                            raise e

        return df_encoded

    def scale_numerical_features(self, df: pd.DataFrame, numerical_features: List[str], fit: bool = True) -> pd.DataFrame:
        """Scale numerical features using StandardScaler."""
        df_scaled = df.copy()

        if fit:
            scaled_data = self.scaler.fit_transform(df_scaled[numerical_features])
        else:
            scaled_data = self.scaler.transform(df_scaled[numerical_features])

        df_scaled[numerical_features] = scaled_data
        return df_scaled


class DataProcessor:
    """Main data processor following Dependency Inversion Principle."""

    def __init__(self, data_generator: DataGenerator, feature_engineer: FeatureEngineer):
        self.data_generator = data_generator
        self.feature_engineer = feature_engineer
        self.validator = DataValidator()

    def process_data(self, regenerate: bool = False) -> pd.DataFrame:
        """Complete data processing pipeline."""
        if regenerate or not self._data_exists():
            logger.info("Generating new dataset...")
            df = self.data_generator.generate_data(app_config.data.num_students)
            self._save_data(df)
        else:
            logger.info("Loading existing dataset...")
            df = self._load_data()

        # Validate data
        quality_report = self.validator.validate_data_quality(df)
        logger.info(f"Data quality report: {quality_report}")

        # Engineer features
        df = self.feature_engineer.create_features(df)

        # Encode categorical features
        df = self.feature_engineer.encode_categorical_features(df, app_config.features.categorical_features)

        return df

    def prepare_train_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Prepare train-test split with proper preprocessing."""
        logger.info("Preparing train-test split...")

        # Select features and target
        feature_cols = app_config.features.numerical_features + app_config.features.categorical_features
        X = df[feature_cols]
        y = df[app_config.features.target_column]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=app_config.data.test_size,
            stratify=y,
            random_state=app_config.data.random_state
        )

        # Scale numerical features
        numerical_features = [col for col in feature_cols if col in app_config.features.numerical_features]
        X_train = self.feature_engineer.scale_numerical_features(X_train, numerical_features, fit=True)
        X_test = self.feature_engineer.scale_numerical_features(X_test, numerical_features, fit=False)

        logger.info(f"Train set: {len(X_train)} samples, Test set: {len(X_test)} samples")
        return X_train, X_test, y_train, y_test

    def _data_exists(self) -> bool:
        """Check if data file exists."""
        return pd.io.common.file_exists(app_config.data.data_path)

    def _load_data(self) -> pd.DataFrame:
        """Load data from file."""
        return pd.read_csv(app_config.data.data_path)

    def _save_data(self, df: pd.DataFrame):
        """Save data to file."""
        df.to_csv(app_config.data.data_path, index=False)
        logger.info(f"Data saved to {app_config.data.data_path}")


# Factory function for creating data processor
def create_data_processor() -> DataProcessor:
    """Factory function to create data processor with dependencies."""
    data_generator = StudentDataGenerator()
    feature_engineer = FeatureEngineer()
    return DataProcessor(data_generator, feature_engineer)

