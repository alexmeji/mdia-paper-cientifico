# Generative AI usage and its impact on university students

Project for the **Master's in Artificial Intelligence** — Universidad Galileo
Course: *Data Management for AI*

A predictive and exploratory study that analyzes, through an end-to-end machine learning workflow,
the relationship between generative AI usage habits, study habits, and two academic outcomes:
**academic performance** (`Post_Semester_GPA`) and **skill retention** (`Skill_Retention_Score`).

## Authors

- Sergio Alexander Hernández Mejicanos (26005501)
- Yoel Fransua Monzón Estrada (12006334)

## Overview

Two **regression** problems are addressed on a dataset of 50,000 students:

1. **Academic performance** (`Post_Semester_GPA`) — includes a complementary analysis of the
   *GPA change* (`Post − Pre`) to isolate the effect of habits.
2. **Skill retention** (`Skill_Retention_Score`).

For each problem, three models (Linear Regression, Random Forest, and XGBoost) are compared using
five metrics: **RMSE, R², adjusted R², MAE, and MAPE**.

## Dataset

*Impact of AI on Students* (Kaggle): https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students
50,000 records · 16 variables · no missing values or duplicates.

## Repository structure

```
.
├── README.md
├── AIPipeline_Complete.ipynb        # Notebook with the full workflow
├── data/
│   └── ai_student_impact_dataset.csv
└── paper/
    └── scientific_paper.pdf          # Scientific paper (deliverable)
```

> Adjust the file names to match the ones you actually uploaded to the repository.

## How to run the notebook

1. Open `AIPipeline_Complete.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Upload the `ai_student_impact_dataset.csv` file to the environment (*Files* panel).
3. Run everything: *Runtime → Run all*.

Main dependencies: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `statsmodels`, `matplotlib`,
`seaborn`, `scipy`, `joblib` (all available by default in Colab).

## Methodology

A seven-stage workflow: data collection, exploratory analysis and preparation (integrity checks,
distributions, anomaly detection with Z-score / Isolation Forest / One-Class SVM, ANOVA, encoding,
normalization, and feature selection), model selection, training, evaluation, hyperparameter tuning
(GridSearchCV), and model serialization.

## Results summary

| Problem | Best model | R² (test) | Main finding |
|---|---|---|---|
| `Post_Semester_GPA` | XGBoost (tuned) | 0.916 | Performance is explained by prior GPA (~88% of importance), not by AI. |
| GPA change (`Post − Pre`) | XGBoost | 0.357 | Traditional study hours and AI usage hours become the dominant factors. |
| `Skill_Retention_Score` | XGBoost (tuned) | 0.225 | `Weekly_GenAI_Hours` is the most influential predictor, with a **negative** association. |

**Overall conclusion:** the effect of generative AI is not uniform — marginal on immediate
performance, but relevant and potentially adverse on knowledge retention when usage is intensive and
dependent. Competence in its use and traditional study habits act as protective factors.

## References

- Jadon, L. (2026). *Impact of AI on Students*. Kaggle.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Chen, T. & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD '16*, 785–794.
