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
| LogisticRegression | 0.6856 | 0.2277 | 0.6081 | 0.3313 | 0.7156 | 0.2932 |
| RandomForest | 0.8694 | 0.3824 | 0.0318 | 0.0587 | 0.6881 | 0.2508 |
| GradientBoosting | 0.8745 | 0.6369 | 0.0464 | 0.0866 | 0.7246 | 0.3096 |
| XGBoost | 0.7097 | 0.2290 | 0.5352 | 0.3208 | 0.6933 | 0.2793 |
| StackingEnsemble | 0.8731 | 0.5578 | 0.0452 | 0.0836 | 0.7213 | 0.3034 |

## Training & Evaluation Rigor
- **Data Split**: 80% Train / 20% Test (Stratified Split, random seed = 42).
- **Imbalance Handling**: Class weights balancing & Stacking Ensemble.
- **Leakage Prevention**: Strictly transformed using scikit-learn Pipelines fitted on training set only.

## Limitations & Ethical Considerations
- **Dataset Scope**: Trained on Brazilian Olist e-commerce orders (2016-2018).
- **Domain Adaptation**: May require recalibration for different geographic regions or seller ecosystems.
