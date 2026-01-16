"""
Configuration module following SEC compliance and university standards.
Centralized configuration management for the Student Risk Prediction System.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Any
from pathlib import Path


@dataclass
class DataConfig:
    """Data configuration settings."""
    data_path: str = "data/student_data.csv"
    test_size: float = 0.2
    random_state: int = 42
    num_students: int = 1000
    programs: List[str] = None

    def __post_init__(self):
        if self.programs is None:
            self.programs = ["BS-AI", "BS-CS", "BS-SE", "BS-DS"]


@dataclass
class ModelConfig:
    """Model configuration settings."""
    model_dir: str = "models"
    scaler_path: str = "models/scaler.pkl"
    model_path: str = "models/student_risk_model.pkl"
    random_state: int = 42

    # Model hyperparameters
    logistic_regression_params: Dict[str, Any] = None
    random_forest_params: Dict[str, Any] = None
    xgboost_params: Dict[str, Any] = None

    def __post_init__(self):
        self.logistic_regression_params = {
            'max_iter': 1000,
            'class_weight': 'balanced',
            'random_state': self.random_state
        }

        self.random_forest_params = {
            'n_estimators': 200,
            'max_depth': 15,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'class_weight': 'balanced',
            'random_state': self.random_state
        }

        self.xgboost_params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': 1,
            'random_state': self.random_state
        }


@dataclass
class FeatureConfig:
    """Feature engineering configuration."""
    numerical_features: List[str] = None
    categorical_features: List[str] = None
    target_column: str = "final_result"

    def __post_init__(self):
        self.numerical_features = [
            "attendance_percentage",
            "quiz_1", "quiz_2", "quiz_3",
            "assignment_1", "assignment_2",
            "midterm_marks",
            "previous_gpa"
        ]

        self.categorical_features = [
            "program",
            "semester"
        ]


@dataclass
class LoggingConfig:
    """Logging configuration."""
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: str = "logs/student_risk_system.log"


@dataclass
class AppConfig:
    """Main application configuration."""
    data: DataConfig = None
    model: ModelConfig = None
    features: FeatureConfig = None
    logging: LoggingConfig = None

    def __post_init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.features = FeatureConfig()
        self.logging = LoggingConfig()

    @classmethod
    def from_env(cls) -> 'AppConfig':
        """Create configuration from environment variables."""
        config = cls()

        # Override with environment variables if they exist
        if os.getenv('DATA_PATH'):
            config.data.data_path = os.getenv('DATA_PATH')
        if os.getenv('MODEL_DIR'):
            config.model.model_dir = os.getenv('MODEL_DIR')
        if os.getenv('LOG_LEVEL'):
            config.logging.log_level = os.getenv('LOG_LEVEL')

        return config


# Global configuration instance
app_config = AppConfig.from_env()


def ensure_directories():
    """Ensure all required directories exist."""
    directories = [
        app_config.model.model_dir,
        "logs",
        "reports",
        "data/processed"
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


# Initialize directories on import
ensure_directories()
