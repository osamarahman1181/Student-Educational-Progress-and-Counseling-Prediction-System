# Model Comparison Report

**Report Generated:** 2026-01-15 17:28:24

## Performance Summary

| Rank | Model | Test F1-Score | CV F1-Score | Overfitting Gap | Recommendation |
|------|-------|---------------|-------------|-----------------|----------------|
| 1 | XGBoost | 0.9797 | 0.9443 | Good | Best |
| 2 | Random Forest | 0.9602 | 0.9284 | Good | Good |
| 3 | SVM | 0.8866 | 0.8774 | Good | Consider |
| 4 | Logistic Regression | 0.7787 | 0.7903 | Good | Not Recommended |

## Detailed Metrics

### XGBoost
- **Accuracy:** 0.9800
- **F1-Score:** 0.9797
- **CV Stability:** 0.0153 (lower is better)
- **Generalization:** Good

### Random Forest
- **Accuracy:** 0.9600
- **F1-Score:** 0.9602
- **CV Stability:** 0.0220 (lower is better)
- **Generalization:** Good

### SVM
- **Accuracy:** 0.8850
- **F1-Score:** 0.8866
- **CV Stability:** 0.0126 (lower is better)
- **Generalization:** Needs Attention

### Logistic Regression
- **Accuracy:** 0.7700
- **F1-Score:** 0.7787
- **CV Stability:** 0.0233 (lower is better)
- **Generalization:** Good

