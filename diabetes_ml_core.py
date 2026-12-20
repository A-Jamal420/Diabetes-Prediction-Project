"""
Core reusable module for Dynamic Data Analysis & Machine Learning (Classification & Regression).
Designed to be dataset-independent while supporting Project 7: Diabetes Prediction (BRFSS2015).
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")

# Optional libraries
try:
    from xgboost import XGBClassifier, XGBRegressor  # type: ignore

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from imblearn.combine import SMOTEENN  # type: ignore
    from imblearn.pipeline import Pipeline as ImbPipeline  # type: ignore

    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

try:
    import openpyxl  # noqa: F401

    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


# ---------------------------------------------------------------------------
# Data Loading & Quality Assessment
# ---------------------------------------------------------------------------

def load_dataset(uploaded_file_or_path: Any) -> pd.DataFrame:
    """Load a CSV or Excel dataset from a file path or Streamlit UploadedFile."""
    name = getattr(uploaded_file_or_path, "name", str(uploaded_file_or_path)).lower()
    if name.endswith((".xlsx", ".xls")):
        if not HAS_OPENPYXL:
            raise ImportError(
                "Excel support requires `openpyxl`. Install it with: pip install openpyxl"
            )
        return pd.read_excel(uploaded_file_or_path)
    return pd.read_csv(uploaded_file_or_path, low_memory=False)


def split_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return lists of numeric and non-numeric (categorical) column names."""
    num_cols = list(df.select_dtypes(include=np.number).columns)
    cat_cols = list(df.select_dtypes(exclude=np.number).columns)
    return num_cols, cat_cols


def compute_data_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a structured, dataset-independent data quality report."""
    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)
    missing_counts = df.isna().sum()
    total_missing = int(missing_counts.sum())
    missing_pct = round(100.0 * total_missing / total_cells, 2)

    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = round(100.0 * duplicate_rows / max(n_rows, 1), 2)

    num_cols, cat_cols = split_column_types(df)
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]

    outlier_summary: Dict[str, int] = {}
    for col in num_cols:
        series = df[col].dropna()
        if series.nunique() <= 2:
            # Skip binary indicator columns for IQR outlier count
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((series < lower) | (series > upper)).sum())
            if n_out > 0:
                outlier_summary[col] = n_out

    # Simple quality score out of 100
    penalty = min(missing_pct * 2.0, 40) + min(duplicate_pct * 0.5, 25) + min(len(constant_cols) * 5, 15)
    quality_score = round(max(0.0, 100.0 - penalty), 1)

    col_summary = pd.DataFrame(
        {
            "Column": df.columns,
            "Dtype": [str(df[c].dtype) for c in df.columns],
            "Non-Null": [int(df[c].notna().sum()) for c in df.columns],
            "Missing": [int(missing_counts[c]) for c in df.columns],
            "Missing %": [round(100.0 * missing_counts[c] / max(n_rows, 1), 2) for c in df.columns],
            "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "IQR Outliers": [outlier_summary.get(c, 0) for c in df.columns],
        }
    )

    return {
        "rows": n_rows,
        "columns": n_cols,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "total_missing": total_missing,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": duplicate_pct,
        "constant_cols": constant_cols,
        "outlier_summary": outlier_summary,
        "quality_score": quality_score,
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
        "column_table": col_summary,
    }


def detect_outliers_mask(series: pd.Series, method: str = "IQR", threshold: float = 1.5) -> pd.Series:
    """Return boolean mask of outliers using IQR or Z-score."""
    clean = pd.to_numeric(series, errors="coerce")
    if method == "IQR":
        q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            return pd.Series(False, index=series.index)
        return (clean < (q1 - threshold * iqr)) | (clean > (q3 + threshold * iqr))
    # Z-score
    std = clean.std()
    if std == 0 or np.isnan(std):
        return pd.Series(False, index=series.index)
    z = (clean - clean.mean()).abs() / std
    return z > threshold


def apply_outlier_treatment(
    df: pd.DataFrame, col: str, method: str = "IQR", threshold: float = 1.5, action: str = "Cap (Winsorize)"
) -> Tuple[pd.DataFrame, int]:
    """Treat outliers in a single numeric column. Returns (updated_df, affected_count)."""
    out = df.copy()
    mask = detect_outliers_mask(out[col], method=method, threshold=threshold)
    count = int(mask.sum())
    if count == 0:
        return out, 0

    if action == "Remove Rows":
        out = out.loc[~mask].reset_index(drop=True)
    elif action == "Cap (Winsorize)":
        if method == "IQR":
            q1, q3 = out[col].quantile(0.25), out[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
        else:
            mean, std = out[col].mean(), out[col].std()
            lower, upper = mean - threshold * std, mean + threshold * std
        out[col] = out[col].clip(lower=lower, upper=upper)
    elif action == "Replace with Median":
        median_val = out.loc[~mask, col].median()
        out.loc[mask, col] = median_val
    return out, count


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Extended descriptive statistics: mean, median, mode, std, min, Q1, Q3, max, skew."""
    num_cols, _ = split_column_types(df)
    if not num_cols:
        return pd.DataFrame()
    rows = []
    for col in num_cols:
        s = df[col].dropna()
        mode_vals = s.mode()
        rows.append(
            {
                "Column": col,
                "Count": int(s.count()),
                "Mean": round(float(s.mean()), 4),
                "Median": round(float(s.median()), 4),
                "Mode": round(float(mode_vals.iloc[0]), 4) if len(mode_vals) else np.nan,
                "Std": round(float(s.std()), 4),
                "Min": round(float(s.min()), 4),
                "Q1 (25%)": round(float(s.quantile(0.25)), 4),
                "Q3 (75%)": round(float(s.quantile(0.75)), 4),
                "Max": round(float(s.max()), 4),
                "Skewness": round(float(s.skew()), 4),
            }
        )
    return pd.DataFrame(rows)


def engineer_diabetes_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Optional automated feature engineering specifically when BRFSS2015 diabetes
    health indicator columns are present. Returns (new_df, added_column_names).
    """
    out = df.copy()
    added: List[str] = []

    if "BMI" in out.columns and "BMI_Category" not in out.columns:
        out["BMI_Category"] = pd.cut(
            out["BMI"],
            bins=[-np.inf, 18.5, 25.0, 30.0, 35.0, np.inf],
            labels=[0, 1, 2, 3, 4],
        ).astype(float)
        added.append("BMI_Category")

    risk_cols = [c for c in ["HighBP", "HighChol", "Smoker", "Stroke", "HeartDiseaseorAttack", "DiffWalk"] if c in out.columns]
    if len(risk_cols) >= 3 and "Risk_Factor_Count" not in out.columns:
        out["Risk_Factor_Count"] = out[risk_cols].sum(axis=1)
        added.append("Risk_Factor_Count")

    if {"GenHlth", "PhysHlth", "MentHlth"}.issubset(out.columns) and "Health_Burden_Score" not in out.columns:
        out["Health_Burden_Score"] = out["GenHlth"] * (1.0 + (out["PhysHlth"] + out["MentHlth"]) / 60.0)
        added.append("Health_Burden_Score")

    if {"Age", "BMI"}.issubset(out.columns) and "Age_x_BMI" not in out.columns:
        out["Age_x_BMI"] = out["Age"] * out["BMI"]
        added.append("Age_x_BMI")

    if {"PhysActivity", "Fruits", "Veggies"}.issubset(out.columns) and "Healthy_Lifestyle_Score" not in out.columns:
        out["Healthy_Lifestyle_Score"] = out["PhysActivity"] + out["Fruits"] + out["Veggies"]
        added.append("Healthy_Lifestyle_Score")

    return out, added


# ---------------------------------------------------------------------------
# Prediction inputs: let users type only RAW values, derive engineered features
# ---------------------------------------------------------------------------

# Which raw columns each engineered feature (see engineer_diabetes_features) is built from.
ENGINEERED_FEATURE_SOURCES: Dict[str, List[str]] = {
    "BMI_Category": ["BMI"],
    "Risk_Factor_Count": ["HighBP", "HighChol", "Smoker", "Stroke", "HeartDiseaseorAttack", "DiffWalk"],
    "Health_Burden_Score": ["GenHlth", "PhysHlth", "MentHlth"],
    "Age_x_BMI": ["Age", "BMI"],
    "Healthy_Lifestyle_Score": ["PhysActivity", "Fruits", "Veggies"],
}


def plan_prediction_inputs(features: List[str], data_columns: List[str]) -> Tuple[List[str], List[str]]:
    """
    Split a model's feature list into:
      - input_features: raw columns the user must supply (form fields / CSV columns)
      - derived_features: engineered features the app can compute itself from those inputs

    An engineered feature is only treated as derivable when its source columns exist in the
    dataset, so datasets with different columns simply fall back to asking for every feature.
    """
    cols = set(data_columns)

    def can_derive(name: str) -> bool:
        sources = ENGINEERED_FEATURE_SOURCES.get(name)
        if not sources:
            return False
        present = [c for c in sources if c in cols]
        needed = 3 if name == "Risk_Factor_Count" else len(sources)  # mirrors engineer_diabetes_features
        return len(present) >= needed

    derived = [f for f in features if can_derive(f)]
    inputs = [f for f in features if f not in derived]
    for f in derived:
        for src in ENGINEERED_FEATURE_SOURCES[f]:
            if src in cols and src not in inputs:
                inputs.append(src)
    return inputs, derived


def derive_model_features(raw_inputs: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Compute engineered features from raw inputs, then return columns in the model's training order."""
    enriched, _ = engineer_diabetes_features(raw_inputs)
    return enriched[features]


# ---------------------------------------------------------------------------
# Class Imbalance Helpers (No external dependency required)
# ---------------------------------------------------------------------------

def resample_training_data(
    X_train: np.ndarray, y_train: np.ndarray, strategy: str, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Balance the training set ONLY (never call on test data!).
    Supports: 'None', 'Random Undersampling', 'Random Oversampling', 'SMOTEENN'.
    """
    if strategy == "None":
        return X_train, y_train

    if strategy == "SMOTEENN":
        if not HAS_IMBLEARN:
            raise ImportError("SMOTEENN requires `imbalanced-learn`. Install: pip install imbalanced-learn")
        return SMOTEENN(random_state=random_state).fit_resample(X_train, y_train)

    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y_train, return_counts=True)
    if len(classes) < 2:
        return X_train, y_train

    indices_by_class = {c: np.where(y_train == c)[0] for c in classes}

    if strategy == "Random Undersampling":
        target_n = int(counts.min())
        chosen = np.concatenate(
            [rng.choice(indices_by_class[c], size=target_n, replace=False) for c in classes]
        )
    elif strategy == "Random Oversampling":
        target_n = int(counts.max())
        chosen = np.concatenate(
            [
                rng.choice(
                    indices_by_class[c],
                    size=target_n,
                    replace=len(indices_by_class[c]) < target_n,
                )
                for c in classes
            ]
        )
    else:
        return X_train, y_train

    rng.shuffle(chosen)
    return X_train[chosen], y_train[chosen]


# ---------------------------------------------------------------------------
# Model Registries (Individual + Ensemble Learning)
# ---------------------------------------------------------------------------

def get_classification_models(random_state: int = 42, use_class_weight: bool = False) -> Dict[str, Any]:
    """Return dictionary of individual and ensemble classification models."""
    cw = "balanced" if use_class_weight else None

    models: Dict[str, Any] = {
        # Individual Models
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, class_weight=cw, random_state=random_state),
        "SVM": SVC(kernel="rbf", probability=True, class_weight=cw, random_state=random_state),
        # Bagging Ensemble Models
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=14, min_samples_leaf=4, class_weight=cw, random_state=random_state, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=4, class_weight=cw, random_state=random_state, n_jobs=-1
        ),
        "Bagging Classifier": BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=10, class_weight=cw, random_state=random_state),
            n_estimators=40,
            random_state=random_state,
            n_jobs=-1,
        ),
        # Boosting Ensemble Models
        "AdaBoost": AdaBoostClassifier(n_estimators=80, learning_rate=0.5, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, max_depth=4, learning_rate=0.08, random_state=random_state
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=180, max_depth=6, learning_rate=0.07, class_weight=cw, random_state=random_state
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.07,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )

    # Combined Ensembles: Soft Voting & Stacking
    models["Voting Ensemble (Soft)"] = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state)),
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=12, class_weight=cw, random_state=random_state, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.07, class_weight=cw, random_state=random_state)),
        ],
        voting="soft",
    )

    models["Stacking Ensemble"] = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state)),
            ("rf", RandomForestClassifier(n_estimators=80, max_depth=12, class_weight=cw, random_state=random_state, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(max_iter=120, max_depth=5, learning_rate=0.08, class_weight=cw, random_state=random_state)),
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=random_state),
        cv=3,
        n_jobs=-1,
    )

    return models


MODEL_CATEGORIES = {
    "Logistic Regression": "Individual",
    "KNN": "Individual",
    "Naive Bayes": "Individual",
    "Decision Tree": "Individual",
    "SVM": "Individual",
    "Random Forest": "Ensemble (Bagging)",
    "Extra Trees": "Ensemble (Bagging)",
    "Bagging Classifier": "Ensemble (Bagging)",
    "AdaBoost": "Ensemble (Boosting)",
    "Gradient Boosting": "Ensemble (Boosting)",
    "Hist Gradient Boosting": "Ensemble (Boosting)",
    "XGBoost": "Ensemble (Boosting)",
    "Voting Ensemble (Soft)": "Ensemble (Voting)",
    "Stacking Ensemble": "Ensemble (Stacking)",
}


def get_regression_models(random_state: int = 42) -> Dict[str, Any]:
    """Return dictionary of regression models for dataset-independent flexibility."""
    models: Dict[str, Any] = {
        "Ridge Regression": Ridge(random_state=random_state),
        "KNN": KNeighborsRegressor(n_neighbors=7, n_jobs=-1),
        "SVR": SVR(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=random_state),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=14, random_state=random_state, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=100, max_depth=14, random_state=random_state, n_jobs=-1),
        "Bagging Regressor": BaggingRegressor(n_estimators=30, random_state=random_state, n_jobs=-1),
        "AdaBoost": AdaBoostRegressor(n_estimators=60, random_state=random_state),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=random_state),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=150, random_state=random_state),
        "Voting Ensemble": VotingRegressor(
            [
                ("rf", RandomForestRegressor(n_estimators=60, max_depth=12, random_state=random_state, n_jobs=-1)),
                ("hgb", HistGradientBoostingRegressor(max_iter=120, random_state=random_state)),
            ]
        ),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.07, random_state=random_state, n_jobs=-1)
    return models


# ---------------------------------------------------------------------------
# Training, Evaluation & Artifact Saving
# ---------------------------------------------------------------------------

def _get_positive_scores(model: Any, X_test: np.ndarray) -> Optional[np.ndarray]:
    """Return probability or decision scores for ROC/AUC calculation."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        if probs.shape[1] == 2:
            return probs[:, 1]
        return probs
    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)
    return None


def evaluate_classification(
    model: Any, X_test: np.ndarray, y_test: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics."""
    n_classes = len(np.unique(y_test))
    scores = _get_positive_scores(model, X_test)

    if n_classes == 2 and scores is not None and hasattr(model, "predict_proba"):
        y_pred = (scores >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)

    avg = "binary" if n_classes == 2 else "weighted"
    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average=avg, zero_division=0)),
        "roc_auc": np.nan,
        "y_pred": y_pred,
        "scores": scores,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, digits=4, zero_division=0),
        "roc_curve": None,
    }

    if scores is not None:
        try:
            if n_classes == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_test, scores))
                fpr, tpr, _ = roc_curve(y_test, scores)
                metrics["roc_curve"] = (fpr, tpr)
            else:
                metrics["roc_auc"] = float(roc_auc_score(y_test, scores, multi_class="ovr", average="weighted"))
        except Exception:
            pass

    return metrics


def get_feature_importance(model: Any, feature_names: List[str]) -> Optional[pd.Series]:
    """Extract feature importance or normalized absolute coefficients."""
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    if hasattr(model, "coef_"):
        coef = np.abs(model.coef_)
        if coef.ndim > 1:
            coef = coef.mean(axis=0)
        return pd.Series(coef, index=feature_names).sort_values(ascending=False)
    return None


def make_model_bundle_bytes(bundle: Dict[str, Any]) -> bytes:
    """Serialize a trained model bundle (model, scaler, selector, features, metadata) to bytes."""
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    buf.seek(0)
    return buf.getvalue()


def complete_model_bundle(bundle: Dict[str, Any], data_columns: List[str]) -> Dict[str, Any]:
    """
    Normalise a saved bundle so the app can use it. Bundles written by the notebook may lack
    some keys that bundles trained inside the app always have; fill those with safe defaults.
    """
    missing = [k for k in ("model_name", "model", "features") if k not in bundle]
    if missing:
        raise ValueError(f"Not a valid model bundle - missing keys: {missing}")

    out = dict(bundle)
    out.setdefault("scaler", None)
    out.setdefault("selector", None)
    out.setdefault("selected_features", list(out["features"]))
    out.setdefault("problem", "Classification")
    out.setdefault("target", "Diabetes_binary")
    out.setdefault("threshold", 0.5)
    if out["problem"] == "Classification" and out.get("label_encoder") is None:
        out["label_encoder"] = LabelEncoder().fit([0, 1])
    if "input_features" not in out or "derived_features" not in out:
        out["input_features"], out["derived_features"] = plan_prediction_inputs(out["features"], list(data_columns))
    return out


def load_pretrained_bundle(path: str, data_columns: List[str]) -> Dict[str, Any]:
    """Load a model bundle saved with joblib from a trusted local path and normalise it."""
    return complete_model_bundle(joblib.load(path), data_columns)


def build_markdown_report(
    dataset_name: str,
    quality: Dict[str, Any],
    cleaning_log: List[str],
    comparison_df: Optional[pd.DataFrame] = None,
    best_model_name: Optional[str] = None,
) -> str:
    """Generate a clean Markdown analysis report suitable for download or presentation."""
    lines = [
        f"# Data Analysis & Machine Learning Report — {dataset_name}",
        "",
        "## 1. Dataset Overview & Quality Summary",
        f"- **Rows:** {quality['rows']:,}",
        f"- **Columns:** {quality['columns']}",
        f"- **Numeric Columns:** {len(quality['numeric_cols'])}",
        f"- **Categorical Columns:** {len(quality['categorical_cols'])}",
        f"- **Missing Values:** {quality['total_missing']:,} ({quality['missing_pct']}%)",
        f"- **Duplicate Rows:** {quality['duplicate_rows']:,} ({quality['duplicate_pct']}%)",
        f"- **Memory Usage:** {quality['memory_mb']} MB",
        f"- **Automated Data Quality Score:** **{quality['quality_score']} / 100**",
        "",
        "### Cleaning Operations Applied",
    ]
    if cleaning_log:
        for step in cleaning_log:
            lines.append(f"- {step}")
    else:
        lines.append("- No manual cleaning operations were applied.")

    if quality["outlier_summary"]:
        lines.extend(["", "### IQR Outlier Summary (Non-binary Numeric Columns)"])
        for col, cnt in quality["outlier_summary"].items():
            lines.append(f"- **{col}**: {cnt:,} outliers")

    if comparison_df is not None and not comparison_df.empty:
        lines.extend(["", "## 2. Machine Learning & Ensemble Model Comparison", ""])
        if best_model_name:
            lines.append(f"**Best Performing Model:** `{best_model_name}`")
            lines.append("")
        cols = list(comparison_df.columns)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, row in comparison_df.iterrows():
            vals = [f"{v:.4f}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else str(v) for v in row]
            lines.append("| " + " | ".join(vals) + " |")

    lines.extend(["", "---", "*Generated automatically by Diabetes & Dynamic ML Analyzer.*"])
    return "\n".join(lines)
