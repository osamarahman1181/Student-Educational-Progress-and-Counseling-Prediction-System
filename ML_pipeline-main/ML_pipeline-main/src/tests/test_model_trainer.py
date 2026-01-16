"""
Unit tests for model training components.
Tests model trainers, evaluators, and hyperparameter tuning.
"""

import unittest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from ..model_trainer import (
    ModelEvaluator, LogisticRegressionTrainer, RandomForestTrainer,
    HyperparameterTuner, ModelManager
)


class TestModelEvaluator(unittest.TestCase):
    """Test model evaluation functionality."""

    def setUp(self):
        self.evaluator = ModelEvaluator()

        # Create sample data
        self.X_train = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [0.1, 0.2, 0.3, 0.4, 0.5]
        })
        self.y_train = pd.Series([0, 1, 0, 1, 0])
        self.X_test = pd.DataFrame({
            'feature1': [6, 7],
            'feature2': [0.6, 0.7]
        })
        self.y_test = pd.Series([1, 0])

        # Mock model
        self.mock_model = MagicMock()
        self.mock_model.predict.return_value = np.array([1, 0])
        self.mock_model.predict_proba.return_value = np.array([[0.3, 0.7], [0.8, 0.2]])

        # Mock trainer
        self.mock_trainer = MagicMock()
        self.mock_trainer.predict.return_value = np.array([1, 0])
        self.mock_trainer.get_model_name.return_value = "Test_Model"

    @patch('src.model_trainer.cross_val_score')
    @patch('src.model_trainer.confusion_matrix')
    @patch('src.model_trainer.f1_score')
    @patch('src.model_trainer.accuracy_score')
    def test_evaluate_model(self, mock_accuracy, mock_f1, mock_cm, mock_cv):
        """Test model evaluation."""
        # Setup mocks
        mock_accuracy.return_value = 0.8
        mock_f1.return_value = 0.75
        mock_cm.return_value = np.array([[1, 0], [0, 1]])
        mock_cv.return_value = np.array([0.7, 0.8, 0.75, 0.72, 0.78])

        result = self.evaluator.evaluate_model(
            self.mock_model, self.mock_trainer,
            self.X_test, self.y_test, self.X_train, self.y_train
        )

        self.assertIn('model_name', result)
        self.assertIn('test_accuracy', result)
        self.assertIn('test_f1', result)
        self.assertIn('cv_mean_f1', result)
        self.assertIn('confusion_matrix', result)

    def test_compare_models(self):
        """Test model comparison."""
        evaluations = {
            'model1': {
                'test_f1': 0.85,
                'cv_mean_f1': 0.82,
                'overfitting_gap': 0.02
            },
            'model2': {
                'test_f1': 0.88,
                'cv_mean_f1': 0.85,
                'overfitting_gap': 0.01
            }
        }

        result = self.evaluator.compare_models(evaluations)

        self.assertEqual(result['best_model'], 'model2')
        self.assertEqual(result['best_f1_score'], 0.88)
        self.assertEqual(len(result['model_rankings']), 2)


class TestLogisticRegressionTrainer(unittest.TestCase):
    """Test Logistic Regression trainer."""

    def setUp(self):
        self.trainer = LogisticRegressionTrainer()

    def test_get_model_name(self):
        """Test model name retrieval."""
        self.assertEqual(self.trainer.get_model_name(), "Logistic_Regression")

    @patch('src.model_trainer.StandardScaler')
    def test_train(self, mock_scaler):
        """Test model training."""
        # Setup mock scaler
        mock_scaler_instance = MagicMock()
        mock_scaler.return_value = mock_scaler_instance

        X_train = pd.DataFrame({'feature1': [1, 2, 3], 'feature2': [0.1, 0.2, 0.3]})
        y_train = pd.Series([0, 1, 0])

        result = self.trainer.train(X_train, y_train)

        self.assertIsInstance(result, Pipeline)
        # Check that pipeline has scaler and model steps
        self.assertIn('scaler', result.named_steps)
        self.assertIn('model', result.named_steps)


class TestRandomForestTrainer(unittest.TestCase):
    """Test Random Forest trainer."""

    def setUp(self):
        self.trainer = RandomForestTrainer()

    def test_get_model_name(self):
        """Test model name retrieval."""
        self.assertEqual(self.trainer.get_model_name(), "Random_Forest")

    @patch('src.model_trainer.StandardScaler')
    def test_train(self, mock_scaler):
        """Test model training."""
        mock_scaler_instance = MagicMock()
        mock_scaler.return_value = mock_scaler_instance

        X_train = pd.DataFrame({'feature1': [1, 2, 3], 'feature2': [0.1, 0.2, 0.3]})
        y_train = pd.Series([0, 1, 0])

        result = self.trainer.train(X_train, y_train)

        self.assertIsInstance(result, Pipeline)
        self.assertIn('scaler', result.named_steps)
        self.assertIn('model', result.named_steps)


class TestHyperparameterTuner(unittest.TestCase):
    """Test hyperparameter tuning functionality."""

    def setUp(self):
        self.tuner = HyperparameterTuner()

    @patch('src.model_trainer.GridSearchCV')
    @patch('src.model_trainer.Pipeline')
    def test_tune_logistic_regression(self, mock_pipeline, mock_grid_search):
        """Test Logistic Regression hyperparameter tuning."""
        # Setup mocks
        mock_pipeline_instance = MagicMock()
        mock_pipeline.return_value = mock_pipeline_instance

        mock_grid_instance = MagicMock()
        mock_grid_instance.best_params_ = {'model__C': 1.0}
        mock_grid_instance.best_score_ = 0.85
        mock_grid_instance.best_estimator_ = mock_pipeline_instance
        mock_grid_search.return_value = mock_grid_instance

        X_train = pd.DataFrame({'feature1': [1, 2, 3], 'feature2': [0.1, 0.2, 0.3]})
        y_train = pd.Series([0, 1, 0])

        result = self.tuner.tune_logistic_regression(X_train, y_train)

        self.assertIn('best_params', result)
        self.assertIn('best_score', result)
        self.assertIn('best_estimator', result)


class TestModelManager(unittest.TestCase):
    """Test model manager functionality."""

    def setUp(self):
        self.manager = ModelManager(
            evaluators=[ModelEvaluator()],
            tuners=[HyperparameterTuner()]
        )

    def test_register_trainer(self):
        """Test trainer registration."""
        mock_trainer = MagicMock()
        self.manager.register_trainer(mock_trainer)

        self.assertIn(mock_trainer, self.manager.trainers)

    @patch('src.model_trainer.ModelManager.evaluate_all_models')
    def test_train_all_models(self, mock_evaluate):
        """Test training all models."""
        # Setup mock trainer
        mock_trainer = MagicMock()
        mock_trainer.train.return_value = MagicMock()
        mock_trainer.get_model_name.return_value = "Test_Model"
        self.manager.register_trainer(mock_trainer)

        X_train = pd.DataFrame({'feature1': [1, 2, 3]})
        y_train = pd.Series([0, 1, 0])

        result = self.manager.train_all_models(X_train, y_train)

        self.assertIn('Test_Model', result)
        mock_trainer.train.assert_called_once_with(X_train, y_train)

    def test_select_best_model(self):
        """Test best model selection."""
        evaluations = {
            'model1': {'test_f1': 0.85},
            'model2': {'test_f1': 0.90}
        }

        with patch.object(self.manager.evaluators[0], 'compare_models') as mock_compare:
            mock_compare.return_value = {'best_model': 'model2', 'best_f1_score': 0.90}

            trained_models = {
                'model2': {'model': MagicMock(), 'trainer': MagicMock()}
            }

            best_name, best_model, best_eval = self.manager.select_best_model(evaluations)

            self.assertEqual(best_name, 'model2')


if __name__ == '__main__':
    unittest.main()


