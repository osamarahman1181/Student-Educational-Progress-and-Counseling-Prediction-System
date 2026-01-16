"""
Reporting utilities for the Student Risk Prediction System.
Generates comprehensive reports following university documentation standards.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any
from datetime import datetime
import json

from ..config import app_config


class ReportGenerator:
    """Report generation utilities following Single Responsibility Principle."""

    def __init__(self):
        self.reports_dir = Path("reports")
        self.reports_dir.mkdir(exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def generate_comprehensive_report(self, results_summary: Dict[str, Any]):
        """Generate comprehensive evaluation report."""
        report_name = f"student_risk_model_report_{self.timestamp}"

        # Generate different report types
        self._generate_summary_report(results_summary, report_name)
        self._generate_detailed_evaluation_report(results_summary, report_name)
        self._generate_visualizations(results_summary, report_name)
        self._generate_model_comparison_report(results_summary, report_name)

        print(f"\nReports generated in {self.reports_dir}/")
        print(f"   - {report_name}_summary.md")
        print(f"   - {report_name}_detailed.md")
        print(f"   - {report_name}_comparison.md")
        print(f"   - {report_name}_visualizations.png")

    def _generate_summary_report(self, results: Dict[str, Any], report_name: str):
        """Generate executive summary report."""
        best_model = results['best_model_name']
        best_eval = results['best_evaluation']

        summary_content = f"""# Student Risk Prediction System - Executive Summary

**Report Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Best Model Selected:** {best_model}

## Key Performance Metrics

### Best Model Performance ({best_model})
- **Test Accuracy:** {best_eval['test_accuracy']:.4f}
- **Test F1-Score:** {best_eval['test_f1']:.4f}
- **Cross-Validation F1-Score:** {best_eval['cv_mean_f1']:.4f} ± {best_eval['cv_std_f1']:.4f}
- **Overfitting Gap:** {best_eval['overfitting_gap']:.4f}

### Dataset Information
- **Total Samples:** {results['data_info']['total_samples']}
- **Training Samples:** {results['data_info']['train_samples']}
- **Test Samples:** {results['data_info']['test_samples']}
- **Features Used:** {len(results['data_info']['features'])}

## Model Performance Comparison

| Model | Test F1-Score | CV F1-Score | Overfitting Gap |
|-------|---------------|-------------|-----------------|
"""

        # Add model comparison table
        for model_name, eval_data in results['all_evaluations'].items():
            summary_content += f"| {model_name.replace('_', ' ')} | {eval_data['test_f1']:.4f} | {eval_data['cv_mean_f1']:.4f} | {eval_data['overfitting_gap']:.4f} |\n"

        summary_content += """

## Recommendations

1. **Deploy Model:** {best_model.replace('_', ' ')} for production use
2. **Monitor Performance:** Regular evaluation against new data
3. **Feature Engineering:** Consider additional features for improved accuracy
4. **Data Quality:** Ensure consistent data collection standards

## Next Steps

- Implement model monitoring and retraining pipeline
- Develop user interface for predictions
- Establish data governance and quality assurance processes
- Conduct user acceptance testing with academic advisors

---
*This report was generated automatically by the Student Risk Prediction System*
"""

        with open(self.reports_dir / f"{report_name}_summary.md", 'w') as f:
            f.write(summary_content)

    def _generate_detailed_evaluation_report(self, results: Dict[str, Any], report_name: str):
        """Generate detailed evaluation report."""
        detailed_content = f"""# Student Risk Prediction System - Detailed Evaluation Report

**Report Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Dataset Overview

### Data Quality Metrics
- Total Records: {results['data_info']['total_samples']}
- Features: {', '.join(results['data_info']['features'])}
- Target Classes: Pass, Probation, Fail

### Class Distribution
"""

        # Add class distribution if available
        detailed_content += "\n## Model Evaluations\n\n"

        for model_name, eval_data in results['all_evaluations'].items():
            detailed_content += f"""### {model_name.replace('_', ' ')}

#### Performance Metrics
- **Training Accuracy:** {eval_data['train_accuracy']:.4f}
- **Test Accuracy:** {eval_data['test_accuracy']:.4f}
- **Training F1-Score:** {eval_data['train_f1']:.4f}
- **Test F1-Score:** {eval_data['test_f1']:.4f}
- **Cross-Validation Mean F1:** {eval_data['cv_mean_f1']:.4f}
- **Cross-Validation Std F1:** {eval_data['cv_std_f1']:.4f}
- **Overfitting Indicator:** {'High' if eval_data['overfitting_gap'] > 0.1 else 'Acceptable'}

#### Classification Report
```
{eval_data['classification_report']}
```

#### Confusion Matrix
```
{eval_data['confusion_matrix']}
```

---
"""

        with open(self.reports_dir / f"{report_name}_detailed.md", 'w') as f:
            f.write(detailed_content)

    def _generate_model_comparison_report(self, results: Dict[str, Any], report_name: str):
        """Generate model comparison report."""
        comparison_content = f"""# Model Comparison Report

**Report Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Performance Summary

| Rank | Model | Test F1-Score | CV F1-Score | Overfitting Gap | Recommendation |
|------|-------|---------------|-------------|-----------------|----------------|
"""

        # Sort models by performance
        sorted_models = sorted(results['all_evaluations'].items(),
                             key=lambda x: x[1]['test_f1'], reverse=True)

        for i, (model_name, eval_data) in enumerate(sorted_models, 1):
            overfitting_status = "High" if eval_data['overfitting_gap'] > 0.1 else "Good"
            recommendation = "Best" if i == 1 else "Good" if i <= 2 else "Consider" if i <= 3 else "Not Recommended"

            comparison_content += f"| {i} | {model_name.replace('_', ' ')} | {eval_data['test_f1']:.4f} | {eval_data['cv_mean_f1']:.4f} | {overfitting_status} | {recommendation} |\n"

        comparison_content += "\n## Detailed Metrics\n\n"

        for model_name, eval_data in sorted_models:
            comparison_content += f"""### {model_name.replace('_', ' ')}
- **Accuracy:** {eval_data['test_accuracy']:.4f}
- **F1-Score:** {eval_data['test_f1']:.4f}
- **CV Stability:** {eval_data['cv_std_f1']:.4f} (lower is better)
- **Generalization:** {'Good' if eval_data['overfitting_gap'] < 0.05 else 'Needs Attention' if eval_data['overfitting_gap'] < 0.1 else 'Poor'}

"""

        with open(self.reports_dir / f"{report_name}_comparison.md", 'w') as f:
            f.write(comparison_content)

    def _generate_visualizations(self, results: Dict[str, Any], report_name: str):
        """Generate performance visualizations."""
        try:
            # Set style
            plt.style.use('default')
            sns.set_palette("husl")

            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Student Risk Prediction Model Performance Analysis',
                        fontsize=16, fontweight='bold')

            # 1. Model Comparison Bar Chart
            model_names = list(results['all_evaluations'].keys())
            f1_scores = [results['all_evaluations'][m]['test_f1'] for m in model_names]

            axes[0, 0].bar(model_names, f1_scores, color='skyblue', alpha=0.7)
            axes[0, 0].set_title('Model F1-Score Comparison')
            axes[0, 0].set_ylabel('F1-Score')
            axes[0, 0].tick_params(axis='x', rotation=45)

            # Add value labels on bars
            for i, v in enumerate(f1_scores):
                axes[0, 0].text(i, v + 0.01, '.3f', ha='center', va='bottom')

            # 2. Overfitting Analysis
            train_scores = [results['all_evaluations'][m]['train_f1'] for m in model_names]
            test_scores = [results['all_evaluations'][m]['test_f1'] for m in model_names]

            x = range(len(model_names))
            axes[0, 1].bar(x, train_scores, width=0.35, label='Training', alpha=0.7)
            axes[0, 1].bar([i + 0.35 for i in x], test_scores, width=0.35, label='Test', alpha=0.7)
            axes[0, 1].set_title('Training vs Test Performance')
            axes[0, 1].set_ylabel('F1-Score')
            axes[0, 1].set_xticks([i + 0.175 for i in x])
            axes[0, 1].set_xticklabels(model_names, rotation=45)
            axes[0, 1].legend()

            # 3. Cross-Validation Stability
            cv_means = [results['all_evaluations'][m]['cv_mean_f1'] for m in model_names]
            cv_stds = [results['all_evaluations'][m]['cv_std_f1'] for m in model_names]

            axes[1, 0].errorbar(model_names, cv_means, yerr=cv_stds, fmt='o-', capsize=5, capthick=2)
            axes[1, 0].set_title('Cross-Validation Stability')
            axes[1, 0].set_ylabel('F1-Score (CV Mean ± Std)')
            axes[1, 0].tick_params(axis='x', rotation=45)

            # 4. Confusion Matrix for Best Model
            best_model_name = results['best_model_name']
            cm = results['best_evaluation']['confusion_matrix']

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1],
                       xticklabels=['Fail', 'Pass', 'Probation'],
                       yticklabels=['Fail', 'Pass', 'Probation'])
            axes[1, 1].set_title(f'Confusion Matrix - {best_model_name.replace("_", " ")}')
            axes[1, 1].set_ylabel('True Label')
            axes[1, 1].set_xlabel('Predicted Label')

            plt.tight_layout()
            plt.savefig(self.reports_dir / f"{report_name}_visualizations.png",
                       dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Warning: Could not generate visualizations: {e}")

    def generate_prediction_report(self, prediction_result: Dict[str, Any]) -> str:
        """Generate prediction report for single student."""
        report_content = f"""# Student Risk Assessment Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Student ID:** {prediction_result['student_id']}

## Prediction Results

### Risk Assessment
- **Predicted Outcome:** {prediction_result['prediction']}
- **Risk Level:** {prediction_result['risk_level']}

### Probability Distribution
"""

        for outcome, prob in prediction_result['probabilities'].items():
            report_content += f"- **{outcome}:** {prob:.3f}\n"

        report_content += "\n## Recommendations\n\n"
        for i, rec in enumerate(prediction_result['recommendations'], 1):
            report_content += f"{i}. {rec}\n"

        report_content += "\n---\n*Generated by Student Risk Prediction System*"

        # Save report
        report_filename = f"student_risk_assessment_{prediction_result['student_id']}_{self.timestamp}.md"
        with open(self.reports_dir / report_filename, 'w') as f:
            f.write(report_content)

        return str(self.reports_dir / report_filename)
