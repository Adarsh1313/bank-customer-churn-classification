# Bank Customer Churn Classification

> Decision tree and k-nearest neighbors models for predicting whether bank customers are likely to churn.

---

## Problem Statement

Retail banks need to identify customers at risk of leaving so retention teams can intervene before relationships and deposits are lost. This project predicts customer churn from customer profile, account usage, and engagement variables, then uses the model findings to recommend how different banking departments should allocate retention resources. Without a churn model, customer-service decisions are more reactive and less targeted.

---

## Dataset

| Property | Detail |
|----------|--------|
| Source | `bank_customer.csv` |
| Size | 10,000 rows x 14 columns |
| Key Features | `Gender`, `CreditScore`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary` |
| Target Variable | `Churn`, indicating whether the customer stayed or left |

---

## Methodology

The workflow encodes binary and categorical fields, performs correlation analysis, and splits the data into 70% training and 30% test sets. Two supervised models are developed: a Decision Tree with hyperparameter tuning over `max_depth` and `min_samples_split`, and a k-nearest neighbors model with Euclidean distance and tuning over neighbor count and weighting strategy. The goal is to compare interpretability and predictive quality while surfacing business-relevant churn drivers.

---

## Results

The tuned Decision Tree outperformed the original tree and also slightly outperformed the reported k-nearest neighbors baseline. The strongest business takeaway from the report is that customer activity, balance, and breadth of product usage were more important for retention than simply owning a credit card.

<!-- Metrics source: project report and notebook outputs -->

| Metric | Score | What It Means |
|--------|-------|---------------|
| Original Decision Tree train accuracy | 0.8513 | The initial tree fit the training set well but still left room for better generalization. |
| Original Decision Tree test accuracy | 0.8060 | The untuned tree already provided a solid baseline for churn prediction. |
| Original Decision Tree F1 score | 0.8873 | The baseline model balanced recall and precision well on the test set. |
| Cross-validated Decision Tree accuracy | 0.7969 | Cross-validation showed slightly lower but more realistic generalization performance. |
| Tuned Decision Tree test accuracy | 0.8170 | Hyperparameter tuning improved out-of-sample classification performance. |
| Tuned Decision Tree precision | 0.8257 | The tuned tree reduced false positive retention flags relative to the baseline. |
| Tuned Decision Tree recall | 0.9743 | The tuned tree captured most true churn cases. |
| Tuned Decision Tree F1 score | 0.8939 | The tuned tree delivered the strongest overall balance among the reported tree results. |
| Initial kNN train accuracy | 0.8689 | The original kNN model fit training data strongly, suggesting some overfitting risk. |
| Initial kNN test accuracy | 0.7730 | The gap between train and test accuracy showed that the first kNN setup was not ideal. |
| Best tuned kNN cross-validation accuracy | 0.7759 | The best tuned kNN configuration used `k=3`, uniform weights, and Euclidean distance. |

---

## Key Findings

- Active membership, balance, and number of products were the most practically useful churn signals across the analysis.
- Tuning the Decision Tree produced the best reported predictive performance for this project.
- Credit card ownership alone had very low value as a retention signal, so credit-card marketing by itself is unlikely to reduce churn.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core analysis language |
| pandas | Data cleaning, feature selection, and transformation |
| numpy | Numerical support for modeling |
| scikit-learn | Decision Tree, kNN, cross-validation, preprocessing, and evaluation metrics |
| statsmodels | Statistical diagnostics support |
| matplotlib and seaborn | Confusion matrices and model evaluation visualizations |
| yellowbrick | Classification report and validation-curve visualization |
| Jupyter Notebook | Interactive experimentation and preserved outputs |

---

## How to Run

```bash
git clone https://github.com/Adarsh1313/bank-customer-churn-classification
cd bank-customer-churn-classification
pip install -r requirements.txt
jupyter notebook bank_customer_decision_tree.ipynb
```

The companion kNN workflow is in `bank_customer_knn.ipynb`.

---

## Future Scope

- Add probability calibration so the churn scores can drive ranked outreach instead of only binary predictions.
- Extend the feature set with transaction history, complaint activity, and digital engagement data.
- Compare the current models against boosted trees and cost-sensitive learning to improve retention targeting efficiency.
