# Model Card — Review-Risk Classification Model (RetailIQ)

## Model Overview
- **Model Type**: Binary Classifier (LogisticRegression)
- **Task**: Predict whether an e-commerce order will result in a negative review score ($\le 2$ stars).
- **Target Variable**: `is_bad_review` (1 = review_score $\le 2$, 0 = review_score $\ge 3$)
- **Framework**: scikit-learn Pipeline (ColumnTransformer + Classifier)

## Performance Metrics Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|----------|-----------|--------|----------|---------|--------|
| Baseline_Dummy | 0.8719 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1281 |
| LogisticRegression | 0.6876 | 0.2296 | 0.6110 | 0.3338 | 0.7154 | 0.2929 |
| RandomForest | 0.8707 | 0.4398 | 0.0342 | 0.0635 | 0.6870 | 0.2495 |
| GradientBoosting | 0.8744 | 0.6319 | 0.0468 | 0.0872 | 0.7251 | 0.3104 |
| XGBoost | 0.7160 | 0.2318 | 0.5263 | 0.3219 | 0.6940 | 0.2820 |
| StackingEnsemble | 0.8735 | 0.5847 | 0.0436 | 0.0811 | 0.7209 | 0.3046 |

## Training & Evaluation Rigor
- **Data Split**: 80% Train / 20% Test (Stratified Split, random seed = 42).
- **Imbalance Handling**: Class weights balancing, Calibrated Probabilities, & Stacking Ensemble.
- **Leakage Prevention**: Strictly transformed using scikit-learn Pipelines fitted on training set only.

## Limitations & Ethical Considerations
- **Dataset Scope**: Trained on Brazilian Olist e-commerce orders (2016-2018).
- **Domain Adaptation**: May require recalibration for different geographic regions or seller ecosystems.
