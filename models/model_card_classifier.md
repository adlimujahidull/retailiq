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
| LogisticRegression | 0.6551 | 0.1882 | 0.5108 | 0.2750 | 0.6308 | 0.2229 |
| RandomForest | 0.8710 | 0.4309 | 0.0216 | 0.0411 | 0.6375 | 0.2165 |
| GradientBoosting | 0.8723 | 0.5556 | 0.0143 | 0.0278 | 0.6365 | 0.2340 |

## Training & Evaluation Rigor
- **Data Split**: 80% Train / 20% Test (Stratified Split, random seed = 42).
- **Imbalance Handling**: Class weights balancing for minority bad-review class.
- **Leakage Prevention**: Strictly transformed using scikit-learn Pipelines fitted on training set only.

## Limitations & Ethical Considerations
- **Dataset Scope**: Trained on Brazilian Olist e-commerce orders (2016-2018).
- **Domain Adaptation**: May require recalibration for different geographic regions or seller ecosystems.
