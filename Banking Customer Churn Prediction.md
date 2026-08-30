# Banking Customer Churn Prediction

## 1. Project Overview

This project develops a machine learning classification system to predict whether a banking customer will churn.

**Target variable:**
- `0` → Customer does not churn
- `1` → Customer churns

The project follows a complete machine learning workflow from data understanding and EDA to model training, hyperparameter tuning, explainability, and deployment preparation.

---

# 2. Machine Learning Workflow

```text
Raw Dataset
     │
     ▼
1. Data Loading & Understanding
     │
     ▼
2. Exploratory Data Analysis (EDA)
     │
     ▼
3. Data Cleaning
     │
     ▼
4. Feature Engineering
     │
     ▼
5. Train-Test Split
     │
     ▼
6. Preprocessing
   ├── Numerical → StandardScaler
   └── Categorical → OneHotEncoder
     │
     ▼
7. Build Preprocessing + Model Pipeline
     │
     ▼
8. Train Multiple ML Models
     │
     ├── Logistic Regression
     ├── Decision Tree
     ├── Random Forest
     ├── Extra Trees
     ├── Gradient Boosting
     ├── KNN
     └── XGBoost
     │
     ▼
9. Evaluate All Models
   ├── Accuracy
   ├── Precision
   ├── Recall
   ├── F1 Score
   └── ROC-AUC
     │
     ▼
10. Compare Models
     │
     ▼
11. Select Best Model
     │
     ▼
12. Hyperparameter Tuning
   └── RandomizedSearchCV
     │
     ▼
13. Compare Tuned vs Original Model
     │
     ▼
14. Final Model Evaluation
   ├── Confusion Matrix
   ├── Classification Report
   └── ROC-AUC
     │
     ▼
15. Feature Importance
     │
     ▼
16. SHAP Explainability
     │
     ▼
17. Save Final Model
     │
     ▼
18. Streamlit Deployment
```

---

# 3. Step-by-Step Project Process

## Step 1 — Data Loading & Understanding

- Loaded the customer churn dataset using Pandas.
- Checked the shape and structure of the dataset.
- Examined data types.
- Checked numerical and categorical variables.
- Reviewed descriptive statistics.

---

## Step 2 — Exploratory Data Analysis (EDA)

Performed EDA to understand customer characteristics and identify patterns related to churn.

### EDA included:

- Distribution analysis
- Categorical variable analysis
- Churn distribution
- Numerical feature analysis
- Relationship between features and churn
- Correlation analysis
- Data visualization using Matplotlib and Seaborn

EDA was used to understand the dataset before building the machine learning models.

---

## Step 3 — Data Cleaning

The dataset was checked for:

- Missing values
- Duplicate records
- Incorrect data types
- Unnecessary columns
- Potential data quality issues

Columns that were not useful for prediction were excluded where appropriate.

---

## Step 4 — Feature Engineering

Features were prepared for machine learning.

The project used:

### Numerical Features

- CreditScore
- Age
- Tenure
- Balance
- NumOfProducts
- HasCrCard
- IsActiveMember
- EstimatedSalary

### Categorical Features

- Geography
- Gender

The target variable was separated from the input features.

---

# 5. Train-Test Split

The dataset was divided into:

- Training data
- Testing data

The training set was used to train the models, while the test set was kept separate for final performance evaluation.

---

# 6. Preprocessing

A preprocessing pipeline was created using Scikit-learn.

### Numerical preprocessing

```text
Numerical Features
       ↓
StandardScaler
```

### Categorical preprocessing

```text
Categorical Features
       ↓
OneHotEncoder
```

Both transformations were combined using `ColumnTransformer`.

The preprocessing and machine learning model were then combined into a single Pipeline.

This ensures that the same preprocessing is applied during training and prediction.

---

# 7. Train Multiple Machine Learning Models

Several classification algorithms were trained and evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Extra Trees
5. Gradient Boosting
6. K-Nearest Neighbors
7. XGBoost

All models were evaluated using the same train-test framework.

---

# 8. Model Evaluation

Each model was evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

ROC-AUC was particularly useful for comparing the models' ability to distinguish churners from non-churners.

---

# 9. Model Comparison

The performance of all models was collected into a comparison table.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.8700 | 0.7928 | 0.4889 | 0.6049 | **0.8708** |
| XGBoost | 0.8690 | 0.7821 | **0.4939** | **0.6054** | 0.8622 |
| Random Forest | 0.8635 | 0.7702 | 0.4693 | 0.5832 | 0.8535 |
| Extra Trees | 0.8615 | 0.7778 | 0.4472 | 0.5679 | 0.8466 |
| KNN | 0.8390 | 0.6680 | 0.4152 | 0.5121 | 0.7828 |
| Logistic Regression | 0.8080 | 0.5891 | 0.1867 | 0.2836 | 0.7748 |
| Decision Tree | 0.7825 | 0.4685 | 0.5111 | 0.4888 | 0.6815 |

Based on the overall comparison, **Gradient Boosting** was selected for further tuning.

---

# 10. Hyperparameter Tuning — RandomizedSearchCV

After comparing the initial models, the best-performing model was selected for further optimization.

### Selected model

**Gradient Boosting**

`RandomizedSearchCV` was then applied to search for better hyperparameters.

The tuning process used:

- 5-fold cross-validation
- 30 parameter combinations
- ROC-AUC scoring
- `random_state=42`
- `n_jobs=-1`

Parameters explored included:

- `learning_rate`
- `n_estimators`
- `max_depth`
- `max_features`
- `min_samples_leaf`
- `min_samples_split`
- `subsample`

---

# 11. Tuned vs Original Model Comparison

The tuned Gradient Boosting model was compared against the original Gradient Boosting model.

### Final tuned Gradient Boosting performance

- **Accuracy:** 0.8720
- **Precision:** 0.8057
- **Recall:** 0.4889
- **F1 Score:** 0.6086
- **ROC-AUC:** 0.8708

This comparison was used to determine whether hyperparameter tuning improved the model.

---

# 12. Final Model Evaluation

The final tuned model was evaluated using:

### Confusion Matrix

Used to examine:

- True Negatives
- False Positives
- False Negatives
- True Positives

### Classification Report

Used to examine:

- Precision
- Recall
- F1 Score
- Support

### ROC-AUC

Used to measure the model's ability to distinguish between churn and non-churn customers.

---

# 13. Feature Importance

Feature importance was calculated from the final Gradient Boosting model.

The transformed feature names were obtained from the preprocessing pipeline using:

```python
get_feature_names_out()
```

The feature importance values were then analyzed to identify which customer characteristics had the greatest influence on the model.

---

# 14. SHAP Explainability

SHAP was used to make the final Gradient Boosting model more interpretable.

SHAP analysis was used to understand:

- Which features are most important
- How individual features influence predictions
- Whether higher or lower feature values increase/decrease churn predictions
- Overall model behavior

A SHAP summary plot was generated for model explainability.

---

# 15. Save the Final Model

After completing the modeling process, the final preprocessing + model pipeline can be saved using `joblib`.

Example:

```python
import joblib

joblib.dump(final_model, "models/best_model.pkl")
```

The saved `.pkl` file contains the trained model pipeline that can later be loaded for prediction.

---

# 16. Streamlit Deployment

The trained model can be deployed using Streamlit.

The deployment workflow is:

```text
User Input
     ↓
Streamlit app.py
     ↓
Saved best_model.pkl
     ↓
Preprocessing
     ↓
Gradient Boosting Model
     ↓
Prediction
     ↓
Churn / No Churn
```

The Streamlit application provides an interactive interface where a user can enter customer information and receive a churn prediction.

---

# 17. Project Structure

```text
Churn_Prediction/
│
├── churn-prediction.ipynb       # Complete ML analysis
│
├── data/
│   └── dataset.csv              # Dataset
│
├── models/
│   └── best_model.pkl           # Final trained pipeline
│
├── app.py                       # Streamlit application
│
├── requirements.txt             # Python dependencies
│
└── README.md                    # Project documentation
```

---

# 18. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Joblib
- Streamlit
- Jupyter Notebook

---

# 19. Final Outcome

The project demonstrates a complete end-to-end machine learning workflow:

**EDA → Feature Engineering → Preprocessing → Multiple Models → Model Evaluation → Model Comparison → Best Model Selection → RandomizedSearchCV → Tuned Model Comparison → Final Evaluation → Feature Importance → SHAP → Model Saving → Streamlit Deployment**

The final tuned Gradient Boosting model achieved approximately **87.2% accuracy and 0.871 ROC-AUC**.