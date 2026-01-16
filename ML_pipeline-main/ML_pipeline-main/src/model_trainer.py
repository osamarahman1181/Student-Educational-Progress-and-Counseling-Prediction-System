"""
Model training module for Student Risk Prediction System.
Follows SOLID principles with proper abstraction and dependency injection.
"""

import pandas as pd
import numpy as np
import joblib
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    classification_report, f1_score, accuracy_score,
    confusion_matrix, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb
import logging

from .config import app_config

logger = logging.getLogger(__name__)


class ModelTrainer(ABC):
    """Abstract base class for model trainers."""

    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """Train the model."""
        pass

    @abstractmethod
    def predict(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Get model name."""
        pass


class LogisticRegressionTrainer(ModelTrainer):
    """Logistic Regression model trainer."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or app_config.model.logistic_regression_params

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Train Logistic Regression model."""
        logger.info("Training Logistic Regression model...")

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(**self.params))
        ])

        pipeline.fit(X_train, y_train)
        return pipeline

    def predict(self, model: Pipeline, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with Logistic Regression."""
        return model.predict(X)

    def get_model_name(self) -> str:
        return "Logistic_Regression"


class RandomForestTrainer(ModelTrainer):
    """Random Forest model trainer."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or app_config.model.random_forest_params

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Train Random Forest model."""
        logger.info("Training Random Forest model...")

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestClassifier(**self.params))
        ])

        pipeline.fit(X_train, y_train)
        return pipeline

    def predict(self, model: Pipeline, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with Random Forest."""
        return model.predict(X)

    def get_model_name(self) -> str:
        return "Random_Forest"


class XGBoostTrainer(ModelTrainer):
    """XGBoost model trainer."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or app_config.model.xgboost_params

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Train XGBoost model."""
        logger.info("Training XGBoost model...")

        # Encode target variable for XGBoost
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_encoded = le.fit_transform(y_train)

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', xgb.XGBClassifier(**self.params))
        ])

        pipeline.fit(X_train, y_encoded)

        # Store label encoder for later use
        pipeline._label_encoder = le
        return pipeline

    def predict(self, model: Pipeline, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with XGBoost."""
        predictions_encoded = model.predict(X)
        le = getattr(model, '_label_encoder', None)
        if le is None:
            # Fallback if label encoder not found
            return predictions_encoded
        return le.inverse_transform(predictions_encoded)

    def get_model_name(self) -> str:
        return "XGBoost"


class SVMTrainer(ModelTrainer):
    """SVM model trainer."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or {
            'C': 1.0,
            'kernel': 'rbf',
            'gamma': 'scale',
            'class_weight': 'balanced',
            'random_state': app_config.data.random_state
        }

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Train SVM model."""
        logger.info("Training SVM model...")

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVC(**self.params))
        ])

        pipeline.fit(X_train, y_train)
        return pipeline

    def predict(self, model: Pipeline, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with SVM."""
        return model.predict(X)

    def get_model_name(self) -> str:
        return "SVM"


class ModelEvaluator:
    """Model evaluation utilities following Single Responsibility Principle."""

    @staticmethod
    def evaluate_model(model: Any, trainer: ModelTrainer, X_test: pd.DataFrame,
                      y_test: pd.Series, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Comprehensive model evaluation."""
        logger.info(f"Evaluating {trainer.get_model_name()} model...")

        # Make predictions
        y_train_pred = trainer.predict(model, X_train)
        y_test_pred = trainer.predict(model, X_test)

        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        train_f1 = f1_score(y_train, y_train_pred, average='weighted')
        test_f1 = f1_score(y_test, y_test_pred, average='weighted')

        # Cross-validation
        # Special handling for XGBoost which needs encoded labels
        if trainer.get_model_name() == "XGBoost":
            from sklearn.preprocessing import LabelEncoder
            le_cv = LabelEncoder()
            y_train_encoded = le_cv.fit_transform(y_train)
            cv_scores = cross_val_score(model, X_train, y_train_encoded, cv=5, scoring='f1_weighted')
        else:
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1_weighted')

        # Confusion matrix
        cm = confusion_matrix(y_test, y_test_pred)

        evaluation_results = {
            'model_name': trainer.get_model_name(),
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_f1': train_f1,
            'test_f1': test_f1,
            'cv_mean_f1': cv_scores.mean(),
            'cv_std_f1': cv_scores.std(),
            'confusion_matrix': cm,
            'classification_report': classification_report(y_test, y_test_pred),
            'overfitting_gap': abs(train_f1 - test_f1)
        }

        return evaluation_results

    @staticmethod
    def compare_models(evaluations: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compare multiple models and select the best one."""
        logger.info("Comparing models...")

        # Sort by test F1-score
        sorted_models = sorted(evaluations.items(),
                             key=lambda x: x[1]['test_f1'],
                             reverse=True)

        best_model_name = sorted_models[0][0]
        best_evaluation = sorted_models[0][1]

        comparison = {
            'best_model': best_model_name,
            'best_f1_score': best_evaluation['test_f1'],
            'model_rankings': [(name, eval['test_f1']) for name, eval in sorted_models],
            'performance_summary': {
                model_name: {
                    'test_f1': eval['test_f1'],
                    'cv_mean_f1': eval['cv_mean_f1'],
                    'overfitting_gap': eval['overfitting_gap']
                }
                for model_name, eval in evaluations.items()
            }
        }

        return comparison


class HyperparameterTuner:
    """Hyperparameter tuning utilities."""

    @staticmethod
    def tune_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Tune Logistic Regression hyperparameters."""
        param_grid = {
            'model__C': [0.1, 1.0, 10.0],
            'model__max_iter': [1000, 2000],
            'model__solver': ['lbfgs', 'liblinear']
        }

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(class_weight='balanced', random_state=app_config.data.random_state))
        ])

        grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1)
        grid_search.fit(X_train, y_train)

        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_
        }

    @staticmethod
    def tune_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Tune Random Forest hyperparameters."""
        param_grid = {
            'model__n_estimators': [100, 200, 300],
            'model__max_depth': [10, 15, 20, None],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4]
        }

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestClassifier(class_weight='balanced', random_state=app_config.data.random_state))
        ])

        grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1)
        grid_search.fit(X_train, y_train)

        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_
        }


class ModelManager:
    """Model management following Dependency Inversion Principle."""

    def __init__(self, evaluators: List[ModelEvaluator],
                 tuners: List[HyperparameterTuner]):
        self.trainers = []
        self.evaluators = evaluators
        self.tuners = tuners

    def register_trainer(self, trainer: ModelTrainer):
        """Register a model trainer."""
        self.trainers.append(trainer)

    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Train all registered models."""
        logger.info("Training all models...")
        trained_models = {}

        for trainer in self.trainers:
            try:
                model = trainer.train(X_train, y_train)
                trained_models[trainer.get_model_name()] = {
                    'model': model,
                    'trainer': trainer
                }
                logger.info(f"Successfully trained {trainer.get_model_name()}")
            except Exception as e:
                logger.error(f"Failed to train {trainer.get_model_name()}: {str(e)}")

        return trained_models

    def evaluate_all_models(self, trained_models: Dict[str, Dict[str, Any]],
                          X_train: pd.DataFrame, y_train: pd.Series,
                          X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Dict[str, Any]]:
        """Evaluate all trained models."""
        logger.info("Evaluating all models...")
        evaluations = {}

        for model_name, model_data in trained_models.items():
            try:
                evaluation = self.evaluators[0].evaluate_model(
                    model_data['model'], model_data['trainer'],
                    X_test, y_test, X_train, y_train
                )
                evaluations[model_name] = evaluation
                logger.info(f"Successfully evaluated {model_name}")
            except Exception as e:
                logger.error(f"Failed to evaluate {model_name}: {str(e)}")

        return evaluations

    def select_best_model(self, evaluations: Dict[str, Dict[str, Any]], trained_models: Dict[str, Dict[str, Any]]) -> Tuple[str, Any, Dict[str, Any]]:
        """Select the best performing model."""
        comparison = self.evaluators[0].compare_models(evaluations)
        best_model_name = comparison['best_model']

        # Get the best model and its evaluation
        best_model_data = trained_models[best_model_name]
        best_evaluation = evaluations[best_model_name]

        logger.info(f"Selected best model: {best_model_name} with F1-score: {comparison['best_f1_score']:.4f}")

        return best_model_name, best_model_data['model'], best_evaluation

    def save_model(self, model: Any, model_name: str, evaluation: Dict[str, Any]):
        """Save the best model and its metadata."""
        logger.info(f"Saving model: {model_name}")

        # Create model directory if it doesn't exist
        import os
        os.makedirs(app_config.model.model_dir, exist_ok=True)

        # Save model
        model_path = f"{app_config.model.model_dir}/{model_name.lower()}_model.pkl"
        joblib.dump(model, model_path)

        # Save evaluation results
        evaluation_path = f"{app_config.model.model_dir}/{model_name.lower()}_evaluation.pkl"
        joblib.dump(evaluation, evaluation_path)

        # Save scaler if it's a pipeline
        if hasattr(model, 'named_steps') and 'scaler' in model.named_steps:
            scaler_path = app_config.model.scaler_path
            joblib.dump(model.named_steps['scaler'], scaler_path)

        # Also save as the main student risk model for easy loading
        main_model_path = f"{app_config.model.model_dir}/student_risk_model.pkl"
        joblib.dump(model, main_model_path)

        logger.info(f"Model saved to {model_path} and {main_model_path}")


# Import StandardScaler here to avoid circular imports
from sklearn.preprocessing import StandardScaler

# Factory function for creating model manager
def create_model_manager() -> ModelManager:
    """Factory function to create model manager with all trainers."""
    manager = ModelManager(evaluators=[ModelEvaluator()], tuners=[HyperparameterTuner()])

    # Register all model trainers
    manager.register_trainer(LogisticRegressionTrainer())
    manager.register_trainer(RandomForestTrainer())
    manager.register_trainer(XGBoostTrainer())
    manager.register_trainer(SVMTrainer())

    return manager
