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
| LogisticRegression | 0.6862 | 0.2262 | 0.5988 | 0.3283 | 0.7119 | 0.2903 |
| RandomForest | 0.8713 | 0.4712 | 0.0367 | 0.0680 | 0.6900 | 0.2593 |
| GradientBoosting | 0.8738 | 0.6084 | 0.0411 | 0.0771 | 0.7200 | 0.3071 |
| XGBoost | 0.7113 | 0.2325 | 0.5450 | 0.3260 | 0.6974 | 0.2858 |

## Training & Evaluation Rigor
- **Data Split**: 80% Train / 20% Test (Stratified Split, random seed = 42).
- **Imbalance Handling**: Class weights balancing for minority bad-review class.
- **Leakage Prevention**: Strictly transformed using scikit-learn Pipelines fitted on training set only.

## Limitations & Ethical Considerations
- **Dataset Scope**: Trained on Brazilian Olist e-commerce orders (2016-2018).
- **Domain Adaptation**: May require recalibration for different geographic regions or seller ecosystems.
