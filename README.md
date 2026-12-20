# Project 7: Diabetes Prediction Using Machine Learning (BRFSS 2015)

A data analysis and machine learning project for **binary classification of diabetes**
(`Diabetes_binary`: `0` = no diabetes, `1` = prediabetes or diabetes) on the BRFSS 2015 health-indicators survey.
It has two parts:

1. **A Jupyter notebook** that cleans the data, explores it, engineers features, trains and compares
   13 individual and ensemble models, tunes one of them and saves the best model.
2. **A Streamlit web application** that works with **any uploaded CSV/Excel dataset** (no hard-coded
   column names for its general features): data exploration, cleaning, EDA, charts, preprocessing,
   model training and comparison (classification and regression), live predictions and exports.

## Results at a glance

Evaluated on a stratified 20% test split (45,895 rows, 15.3% positive). All 13 models are class-balanced, so
the threshold metrics below are comparable; models are ranked by ROC-AUC.

| Rank | Model | ROC-AUC | Recall | F1-Score |
| --- | --- | --- | --- | --- |
| 1 | Gradient Boosting (saved model) | 0.8198 | 0.7954 | 0.4527 |
| 2 | XGBoost | 0.8195 | 0.7889 | 0.4537 |
| 3 | Hist Gradient Boosting | 0.8194 | 0.7937 | 0.4538 |
| 4 | Stacking Ensemble | 0.8189 | 0.7829 | 0.4556 |
| 5 | Voting Ensemble (Soft) | 0.8183 | 0.7682 | 0.4589 |
| 9 | Logistic Regression (best individual model) | 0.8129 | 0.7616 | 0.4533 |

Ensembles beat the best individual model only slightly (about +0.007 AUC). The full table, ROC curves,
confusion matrix, feature importance and discussion are in the notebook and the project report.

## Project structure

```text
diabetes_project/
├── app.py                                   # Streamlit web application (8 sections)
├── diabetes_ml_core.py                      # Reusable, dataset-independent ML & EDA module used by app.py
├── Diabetes_Prediction_BRFSS2015.ipynb      # Reproducible notebook for the BRFSS 2015 dataset
├── diabetes_binary_health_indicators_BRFSS2015.csv   # Original dataset (see "Dataset")
├── best_diabetes_model.joblib               # Best model bundle saved by the notebook (used by the app)
├── model_comparison_results.csv             # Model comparison table saved by the notebook
├── requirements.txt                         # Python dependencies
├── run_app.bat                              # One-click launcher for Windows
├── docs/                                    # Project report and presentation slides
└── README.md                                # This file
```

The notebook also writes `diabetes_binary_health_indicators_BRFSS2015_feature_engineered.csv`
(the cleaned, feature-engineered data). It is generated, so it does not need to be committed.

## Requirements

- Python **3.10 or newer** (developed on Windows with Python 3.12 to 3.14)
- The packages in `requirements.txt` (`numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`,
  `streamlit`, `joblib`, `nbformat`, `openpyxl`, `xgboost`)
- To run the notebook you also need Jupyter, for example `pip install jupyter`, or any editor that supports
  notebooks (such as VS Code with the Python and Jupyter extensions)

## Quick start: run the web app

### Windows (one click)

Double-click **`run_app.bat`**. It finds Python (`py -3`, then `python`), installs the packages from
`requirements.txt` and starts the app; your browser opens automatically. The first run can take a few minutes.
Close the window to stop the app.

### Any operating system

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Dataset

The original dataset is included in this repository:
`diabetes_binary_health_indicators_BRFSS2015.csv` (253,680 rows x 22 columns, no missing values).
It is also available on Kaggle:
[Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset?select=diabetes_binary_health_indicators_BRFSS2015.csv).

- **Notebook:** keep the CSV in the same folder as the notebook.
- **App:** upload it from the sidebar (**Upload Dataset**), or keep it next to `app.py` and click
  **Load local BRFSS2015 dataset**.

## Run the notebook

1. Put the dataset CSV next to `Diabetes_Prediction_BRFSS2015.ipynb`.
2. Open the notebook and choose **Run All**. Every random step uses `random_state=42`. Gradient Boosting is the
   slowest model (roughly one to two minutes); the whole notebook takes a few minutes.
3. It writes `best_diabetes_model.joblib`, `model_comparison_results.csv` and the feature-engineered CSV into
   the same folder. Close these files in Excel before re-running, otherwise Windows refuses to overwrite them.

| Notebook section | Content |
| --- | --- |
| 1. Import & load | Libraries, dataset loading |
| 2. Data cleaning | Missing values, 24,206 duplicate rows removed, IQR outlier inspection with justification |
| 3. EDA | Class balance, correlation heatmap, key indicators vs diabetes |
| 4. Feature engineering & split | 5 engineered features, stratified 80/20 split, scaling fitted on the training split only |
| 5. Models | 13 individual and ensemble models, class-imbalance handling, comparison table |
| 6. ROC curves | All models on one chart |
| 7. Best model | Classification report, confusion matrix, feature importance |
| 8. Tuning | `RandomizedSearchCV` on HistGradientBoosting |
| 9. Save | Model bundle and comparison CSV |
| 10. Conclusions | Findings, limitations, future work |

## Web application sections

| Section | Features |
| --- | --- |
| **1. Dashboard** | Rows, columns, missing %, duplicates, automatic data quality score and column report |
| **2. Data Explorer** | CSV/Excel upload, head/tail/random preview, column types, descriptive statistics, unique values |
| **3. Data Cleaning** | Duplicates, missing-value imputation, type conversion, label normalization, out-of-range repair, IQR and Z-score outlier treatment |
| **4. EDA** | Extended statistics (mean, median, mode, std, min, Q1, Q3, max, skew), group-by explorer, correlation with a chosen target |
| **5. Visualizations** | Histogram, count/bar, pie, box, violin, scatter, line, correlation heatmap; PNG download for each chart |
| **6. Preprocessing** | Automated BRFSS feature engineering, ordinal and one-hot encoding |
| **7. Machine Learning & Ensembles** | Choose any target, features and problem type (classification or regression); compare individual and ensemble models; ROC curves, confusion matrix, feature importance, optional 5-fold CV; single-record and batch predictions |
| **8. Export & Reports** | Cleaned data (CSV/Excel), model comparison CSV, trained model bundle (`.joblib`), automatic Markdown analysis report |

**Using the saved model:** with `best_diabetes_model.joblib` next to `app.py`, open section 7, the
**Predict** tab, and click **Use pre-trained model (no training needed)**. You then enter the raw survey answers
and the app computes the engineered features itself.

**Faster path:** upload `diabetes_binary_health_indicators_BRFSS2015_feature_engineered.csv` (generated by the
notebook), go straight to section 7 and `Diabetes_binary` is already selected as the target. The app trains on a
20,000-row sample by default (change **Sample rows**), so its numbers differ slightly from the notebook.

## Class imbalance handling

Only about 15% of respondents are positive.

**Notebook:** every model is balanced, with class weights instead of synthetic samples:

| Method | Models |
| --- | --- |
| `class_weight="balanced"` | Logistic Regression, Decision Tree, Random Forest, Extra Trees, Bagging, HistGradientBoosting, Voting, and the base models and meta-learner of Stacking |
| `scale_pos_weight` | XGBoost |
| balanced `sample_weight` in `fit()` | AdaBoost, Gradient Boosting |
| equal class priors | Naive Bayes |
| balanced 20k + 20k training subset | KNN (it has no weighting option) |

SMOTE/SMOTEENN was not used: almost all features are binary or ordinal survey codes, so interpolation creates
impossible patients (for example `HighBP = 0.4`) and breaks engineered features such as `Age_x_BMI`.

**App:** section 7 offers *Class Weight (balanced)* (the default), random undersampling, random oversampling and,
if `imbalanced-learn` is installed (`pip install imbalanced-learn`), SMOTEENN. The class-weight option applies to
Logistic Regression, Decision Tree, SVM, Random Forest, Extra Trees, Bagging, HistGradientBoosting and the base
models of Voting and Stacking. It does **not** affect KNN, Naive Bayes, AdaBoost, Gradient Boosting or XGBoost;
choose undersampling or oversampling to balance those.

## Data leakage prevention

- The train/test split is done **before** any scaling, feature selection or resampling.
- `StandardScaler`/`MinMaxScaler` and `SelectKBest` are fitted **only** on the training split.
- In the app, resampling is applied only to the training data, and the optional cross-validation wraps scaling
  and selection inside a scikit-learn `Pipeline`.
- In the notebook, hyper-parameter tuning cross-validates on the already-scaled training split (the scaler saw the
  whole training split, not each fold); the test set is used once, at the end.

## Testing with a new dataset

The app and `diabetes_ml_core.py` use no hard-coded column names for their general features. Upload any other
CSV/Excel dataset, clean it in section 3, then pick the target, features and problem type
(classification or regression) in section 7. Only the *Automated Feature Engineering* button and the
*prediction form's derived features* are specific to the BRFSS columns.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `run_app.bat` says Python was not found | Install Python 3.10+ from python.org and tick **Add python.exe to PATH**, then run the file again |
| `PermissionError ... model_comparison_results.csv` when running the notebook | The file is open in Excel or another program. Close it and re-run the cell |
| "Use pre-trained model" fails to load | The model was saved with a different scikit-learn version. Re-run the notebook's last cells with the same Python that runs the app |
| SMOTEENN is missing from the app | `pip install imbalanced-learn` (optional) |
| `wmic` / `UnicodeDecodeError` message printed during training on Windows | A harmless joblib warning about counting CPU cores; results are not affected |

## Known limitations

- The data are self-reported survey answers with no lab values (such as glucose or HbA1c), so model accuracy
  has a ceiling: more than ten very different models score between about 0.80 and 0.82 ROC-AUC.
- Models are compared at the default 0.5 threshold; the probabilities of class-weighted models are risk scores,
  not calibrated probabilities.
- The analysis report generated by the app is Markdown, not PDF.