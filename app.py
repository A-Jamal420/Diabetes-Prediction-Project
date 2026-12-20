"""
Dynamic Data Analysis & Machine Learning Web Application
Project 7: Diabetes Prediction Using Machine Learning (BRFSS2015)

Works dynamically with ANY uploaded CSV / Excel dataset (no hardcoded columns required).
"""

from __future__ import annotations

import io
import os
import time
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from diabetes_ml_core import (
    HAS_IMBLEARN,
    HAS_OPENPYXL,
    HAS_XGBOOST,
    MODEL_CATEGORIES,
    apply_outlier_treatment,
    build_markdown_report,
    compute_data_quality_report,
    compute_descriptive_stats,
    derive_model_features,
    detect_outliers_mask,
    engineer_diabetes_features,
    evaluate_classification,
    get_classification_models,
    get_feature_importance,
    get_regression_models,
    load_dataset,
    load_pretrained_bundle,
    make_model_bundle_bytes,
    plan_prediction_inputs,
    resample_training_data,
    split_column_types,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Diabetes & Dynamic ML Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid")


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    """Convert a Matplotlib figure to PNG bytes for download."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def reset_session_data(df: pd.DataFrame, name: str) -> None:
    st.session_state.raw_data = df.copy()
    st.session_state.data = df.copy()
    st.session_state.file_name = name
    st.session_state.cleaning_log = []
    st.session_state.comparison_df = None
    st.session_state.trained_bundle = None
    st.session_state.model_results = {}


# ---------------------------------------------------------------------------
# Sidebar: Dataset Upload & Navigation
# ---------------------------------------------------------------------------

st.sidebar.title("🩺 Project 7: ML Analyzer")
st.sidebar.caption("Dynamic Data Analysis, Cleaning, EDA, Visualization & Ensemble ML")

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset (CSV or Excel)",
    type=["csv", "xlsx", "xls"] if HAS_OPENPYXL else ["csv"],
)

# Optional quick-load if the BRFSS2015 file is placed in the project folder
LOCAL_CANDIDATES = [
    os.path.join(os.path.dirname(__file__), "diabetes_binary_health_indicators_BRFSS2015.csv"),
    os.path.join(os.path.dirname(__file__), "..", "diabetes_binary_health_indicators_BRFSS2015.csv"),
]
local_found = next((p for p in LOCAL_CANDIDATES if os.path.exists(p)), None)

# Optional: model bundle saved by the notebook (best_diabetes_model.joblib), loaded only from the app's own folder
PRETRAINED_CANDIDATES = [
    os.path.join(os.path.dirname(__file__), "best_diabetes_model.joblib"),
    os.path.join(os.path.dirname(__file__), "..", "best_diabetes_model.joblib"),
]

if uploaded_file is not None:
    if st.session_state.get("file_name") != uploaded_file.name:
        try:
            df_loaded = load_dataset(uploaded_file)
            reset_session_data(df_loaded, uploaded_file.name)
            st.sidebar.success(f"Loaded `{uploaded_file.name}`")
        except Exception as e:
            st.sidebar.error(f"Failed to load file: {e}")
            st.stop()
elif "data" not in st.session_state and local_found is not None:
    if st.sidebar.button("Load local BRFSS2015 dataset"):
        try:
            df_loaded = load_dataset(local_found)
            reset_session_data(df_loaded, os.path.basename(local_found))
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Error loading local file: {e}")

if "data" not in st.session_state:
    st.title("🩺 Project 7: Diabetes Prediction & Dynamic ML Studio")
    st.info(
        "Upload a **CSV** or **Excel** dataset from the sidebar to start. "
        "This app is fully dynamic and works with **any tabular dataset**, "
        "including `diabetes_binary_health_indicators_BRFSS2015.csv`."
    )
    with st.expander("How to get the Diabetes BRFSS2015 dataset", expanded=True):
        st.markdown(
            """
            1. Download `diabetes_binary_health_indicators_BRFSS2015.csv` from Kaggle:
               [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset?select=diabetes_binary_health_indicators_BRFSS2015.csv)
            2. Upload it using the **Upload Dataset** widget on the left sidebar (or place it inside `diabetes_project/` and click **Load local BRFSS2015 dataset**).
            3. Explore all 8 sections: Dashboard, Data Explorer, Data Cleaning, EDA, Visualization, Preprocessing, Machine Learning & Ensemble Learning, and Export.
            """
        )
    st.stop()

data: pd.DataFrame = st.session_state.data
file_name: str = st.session_state.file_name
num_cols, cat_cols = split_column_types(data)

# Reset button in sidebar
if st.sidebar.button("↺ Reset to original dataset"):
    st.session_state.data = st.session_state.raw_data.copy()
    st.session_state.cleaning_log = []
    st.rerun()

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Dashboard",
        "2. Data Explorer",
        "3. Data Cleaning",
        "4. Exploratory Data Analysis",
        "5. Visualizations",
        "6. Data Preprocessing",
        "7. Machine Learning & Ensembles",
        "8. Export & Reports",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(
    f"**Dataset:** `{file_name}`  \n"
    f"**Shape:** {data.shape[0]:,} × {data.shape[1]}  \n"
    f"**Cleaning steps:** {len(st.session_state.cleaning_log)}"
)

# ---------------------------------------------------------------------------
# 1. Dashboard
# ---------------------------------------------------------------------------

if page == "1. Dashboard":
    st.title("📊 Dataset Dashboard & Data Quality Overview")
    quality = compute_data_quality_report(data)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{quality['rows']:,}")
    c2.metric("Columns", f"{quality['columns']}")
    c3.metric("Missing Cells", f"{quality['total_missing']:,}", f"{quality['missing_pct']}%")
    c4.metric("Duplicate Rows", f"{quality['duplicate_rows']:,}", f"{quality['duplicate_pct']}%")
    c5.metric("Quality Score", f"{quality['quality_score']}/100")

    st.divider()
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Automatic Column Quality Report")
        st.dataframe(quality["column_table"], use_container_width=True, height=360)
    with right:
        st.subheader("Dataset Composition")
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.bar(
            ["Numeric", "Categorical"],
            [len(quality["numeric_cols"]), len(quality["categorical_cols"])],
            color=["#2b6cb0", "#dd6b20"],
        )
        ax.set_ylabel("Count of Columns")
        ax.set_title("Column Types")
        st.pyplot(fig)
        plt.close(fig)

        if quality["constant_cols"]:
            st.warning(f"Constant columns detected: {quality['constant_cols']}")
        if quality["outlier_summary"]:
            st.info(f"IQR outliers detected in {len(quality['outlier_summary'])} non-binary numeric column(s).")
        st.caption(f"Estimated memory usage: **{quality['memory_mb']} MB**")

    if st.session_state.cleaning_log:
        with st.expander("Applied Cleaning Log", expanded=False):
            for entry in st.session_state.cleaning_log:
                st.markdown(f"- {entry}")

# ---------------------------------------------------------------------------
# 2. Data Explorer
# ---------------------------------------------------------------------------

elif page == "2. Data Explorer":
    st.title("🔎 Data Explorer")
    tab1, tab2, tab3, tab4 = st.tabs(["Preview", "Columns & Types", "Descriptive Stats", "Unique Values"])

    with tab1:
        view_mode = st.radio("Preview mode", ["Head", "Tail", "Random Sample"], horizontal=True)
        n_rows = st.slider("Number of rows to display", 5, min(200, len(data)), min(10, len(data)))
        if view_mode == "Head":
            st.dataframe(data.head(n_rows), use_container_width=True)
        elif view_mode == "Tail":
            st.dataframe(data.tail(n_rows), use_container_width=True)
        else:
            st.dataframe(data.sample(n_rows, random_state=42), use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        c1.write(f"**Numeric columns ({len(num_cols)}):**")
        c1.write(num_cols)
        c2.write(f"**Categorical / Non-numeric columns ({len(cat_cols)}):**")
        c2.write(cat_cols)
        info_df = pd.DataFrame(
            {
                "Column": data.columns,
                "Data Type": data.dtypes.astype(str).values,
                "Non-Null Count": data.notna().sum().values,
                "Null Count": data.isna().sum().values,
                "Unique Values": [data[c].nunique(dropna=True) for c in data.columns],
            }
        )
        st.dataframe(info_df, use_container_width=True)

    with tab3:
        st.dataframe(data.describe(include="all").T, use_container_width=True)

    with tab4:
        col_sel = st.selectbox("Inspect unique values of column", data.columns)
        vc = data[col_sel].value_counts(dropna=False).head(30).reset_index()
        vc.columns = [col_sel, "Count"]
        vc["Percent %"] = (vc["Count"] / len(data) * 100).round(2)
        st.dataframe(vc, use_container_width=True)

# ---------------------------------------------------------------------------
# 3. Data Cleaning
# ---------------------------------------------------------------------------

elif page == "3. Data Cleaning":
    st.title("🧹 Data Cleaning & Quality Repair")

    # 3.1 Duplicates
    st.subheader("1. Duplicate Records")
    dup_count = int(data.duplicated().sum())
    c1, c2 = st.columns([2, 1])
    c1.write(f"Detected duplicate rows: **{dup_count:,}** ({dup_count / max(len(data), 1) * 100:.2f}%)")
    if c2.button("Drop Duplicate Rows", disabled=dup_count == 0):
        st.session_state.data = data.drop_duplicates().reset_index(drop=True)
        st.session_state.cleaning_log.append(f"Dropped {dup_count:,} duplicate rows.")
        st.success(f"Removed {dup_count:,} duplicate rows.")
        st.rerun()

    st.divider()

    # 3.2 Missing values
    st.subheader("2. Missing Values")
    missing_df = data.isna().sum()
    missing_df = missing_df[missing_df > 0]
    if missing_df.empty:
        st.success("No missing values detected in the current dataset.")
    else:
        st.dataframe(
            pd.DataFrame({"Column": missing_df.index, "Missing": missing_df.values, "Missing %": (missing_df.values / len(data) * 100).round(2)}),
            use_container_width=True,
        )
        m_col = st.selectbox("Column to impute", list(missing_df.index))
        strategy = st.selectbox("Imputation strategy", ["Mean", "Median", "Mode", "Drop Rows with NaN"])
        if st.button("Apply Missing Value Strategy"):
            if strategy == "Drop Rows with NaN":
                before = len(data)
                st.session_state.data = data.dropna(subset=[m_col]).reset_index(drop=True)
                st.session_state.cleaning_log.append(f"Dropped {before - len(st.session_state.data)} rows with NaN in `{m_col}`.")
            elif strategy == "Mean" and m_col in num_cols:
                val = data[m_col].mean()
                st.session_state.data[m_col] = data[m_col].fillna(val)
                st.session_state.cleaning_log.append(f"Imputed `{m_col}` NaN with Mean ({val:.3f}).")
            elif strategy == "Median" and m_col in num_cols:
                val = data[m_col].median()
                st.session_state.data[m_col] = data[m_col].fillna(val)
                st.session_state.cleaning_log.append(f"Imputed `{m_col}` NaN with Median ({val:.3f}).")
            elif strategy == "Mode":
                val = data[m_col].mode().iloc[0]
                st.session_state.data[m_col] = data[m_col].fillna(val)
                st.session_state.cleaning_log.append(f"Imputed `{m_col}` NaN with Mode ({val}).")
            else:
                st.warning("Mean/Median require a numeric column.")
            st.rerun()

    st.divider()

    # 3.3 Type Conversion & Label Normalization
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("3. Convert Types / Fix Labels")
        if cat_cols:
            to_num = st.multiselect("Convert object columns to numeric", cat_cols)
            if st.button("Convert to Numeric") and to_num:
                for col in to_num:
                    st.session_state.data[col] = pd.to_numeric(data[col], errors="coerce")
                st.session_state.cleaning_log.append(f"Converted to numeric: {to_num}")
                st.rerun()

            lbl_cols = st.multiselect("Normalize text labels (strip & title case)", cat_cols)
            if st.button("Normalize Labels") and lbl_cols:
                for col in lbl_cols:
                    st.session_state.data[col] = data[col].astype(str).str.strip().str.title()
                st.session_state.cleaning_log.append(f"Normalized text labels: {lbl_cols}")
                st.rerun()
        else:
            st.info("No categorical/text columns to convert or normalize.")

    with c2:
        st.subheader("4. Drop Columns")
        drop_cols = st.multiselect("Select columns to drop", list(data.columns))
        if st.button("Drop Selected Columns") and drop_cols:
            st.session_state.data = data.drop(columns=drop_cols)
            st.session_state.cleaning_log.append(f"Dropped columns: {drop_cols}")
            st.rerun()

    st.divider()

    # 3.4 Incorrect / Out-of-range Values
    st.subheader("5. Incorrect / Out-of-Range Values")
    if num_cols:
        r1, r2, r3, r4 = st.columns(4)
        rng_col = r1.selectbox("Column", num_cols, key="rng_col")
        min_v = r2.number_input("Min valid", value=float(data[rng_col].min()))
        max_v = r3.number_input("Max valid", value=float(data[rng_col].max()))
        rep_opt = r4.selectbox("Replace with", ["Median", "Absolute Value", "Clip to Range", "NaN"])
        wrong_mask = (data[rng_col] < min_v) | (data[rng_col] > max_v)
        st.caption(f"Values outside [{min_v}, {max_v}]: **{int(wrong_mask.sum()):,}**")
        if st.button("Fix Out-of-Range Values") and wrong_mask.any():
            updated = data.copy()
            if rep_opt == "Median":
                updated.loc[wrong_mask, rng_col] = updated.loc[~wrong_mask, rng_col].median()
            elif rep_opt == "Absolute Value":
                updated.loc[wrong_mask, rng_col] = updated.loc[wrong_mask, rng_col].abs()
            elif rep_opt == "Clip to Range":
                updated[rng_col] = updated[rng_col].clip(lower=min_v, upper=max_v)
            else:
                updated.loc[wrong_mask, rng_col] = np.nan
            st.session_state.data = updated
            st.session_state.cleaning_log.append(
                f"Fixed {int(wrong_mask.sum()):,} out-of-range values in `{rng_col}` using {rep_opt}."
            )
            st.rerun()

    st.divider()

    # 3.5 Outlier Detection & Treatment
    st.subheader("6. Outlier Detection & Treatment (IQR / Z-Score)")
    if num_cols:
        o1, o2, o3, o4 = st.columns(4)
        out_col = o1.selectbox("Numeric column", num_cols, key="out_col")
        out_method = o2.selectbox("Method", ["IQR", "Z-Score"])
        default_thr = 1.5 if out_method == "IQR" else 3.0
        out_thr = o3.number_input("Threshold", value=default_thr, min_value=0.5, step=0.5)
        out_action = o4.selectbox("Action", ["Cap (Winsorize)", "Replace with Median", "Remove Rows"])

        mask = detect_outliers_mask(data[out_col], method=out_method, threshold=float(out_thr))
        st.write(f"Detected outliers in `{out_col}` ({out_method}, threshold={out_thr}): **{int(mask.sum()):,}** ({mask.mean() * 100:.2f}%)")
        if st.button("Apply Outlier Treatment") and mask.any():
            updated, affected = apply_outlier_treatment(data, out_col, out_method, float(out_thr), out_action)
            st.session_state.data = updated
            st.session_state.cleaning_log.append(
                f"Treated {affected:,} outliers in `{out_col}` via {out_method} ({out_action})."
            )
            st.rerun()

# ---------------------------------------------------------------------------
# 4. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------

elif page == "4. Exploratory Data Analysis":
    st.title("🔍 Exploratory Data Analysis (EDA)")

    st.subheader("Extended Descriptive Statistics")
    stats_df = compute_descriptive_stats(data)
    if not stats_df.empty:
        st.dataframe(stats_df, use_container_width=True)
    else:
        st.warning("No numeric columns available for statistical summary.")

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Group-By & Aggregation Explorer")
        grp_col = st.selectbox("Group by column", list(data.columns), key="eda_grp")
        if num_cols:
            agg_cols = st.multiselect("Aggregate numeric columns", num_cols, default=num_cols[: min(3, len(num_cols))])
            agg_fn = st.selectbox("Aggregation function", ["mean", "median", "sum", "count", "std", "min", "max"])
            if agg_cols and data[grp_col].nunique(dropna=True) <= 50:
                res = data.groupby(grp_col)[agg_cols].agg(agg_fn).round(3)
                st.dataframe(res, use_container_width=True)
            elif agg_cols:
                st.info("Selected grouping column has more than 50 unique values.")

    with c2:
        st.subheader("Target Correlation Analysis")
        if len(num_cols) >= 2:
            target_eda = st.selectbox("Select target / reference numeric column", num_cols, key="eda_target")
            corr_series = data[num_cols].corr()[target_eda].drop(target_eda).sort_values(key=abs, ascending=False)
            corr_df = corr_series.reset_index()
            corr_df.columns = ["Feature", f"Correlation with {target_eda}"]
            st.dataframe(corr_df, use_container_width=True)

            fig, ax = plt.subplots(figsize=(6, 4))
            top_corr = corr_series.head(12).sort_values()
            colors = ["#c53030" if v > 0 else "#2b6cb0" for v in top_corr.values]
            ax.barh(top_corr.index, top_corr.values, color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(f"Top Correlations with {target_eda}")
            st.pyplot(fig)
            plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Visualizations
# ---------------------------------------------------------------------------

elif page == "5. Visualizations":
    st.title("📈 Interactive Data Visualizations")

    plot_type = st.selectbox(
        "Choose visualization type",
        [
            "Histogram",
            "Count Plot / Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Violin Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap",
        ],
    )

    sample_n = len(data)
    if len(data) > 25000 and plot_type in {"Scatter Plot", "Box Plot", "Violin Plot"}:
        sample_n = st.slider("Sample rows for faster plotting", 1000, min(50000, len(data)), 10000)
        plot_df = data.sample(sample_n, random_state=42)
    else:
        plot_df = data

    fig, ax = plt.subplots(figsize=(8, 4.8))
    valid_plot = True

    if plot_type == "Histogram":
        if not num_cols:
            valid_plot = False
        else:
            col = st.selectbox("Column", num_cols)
            bins = st.slider("Bins", 5, 100, 30)
            hue = st.selectbox("Optional group (hue)", [None] + [c for c in data.columns if data[c].nunique() <= 6])
            sns.histplot(data=plot_df, x=col, bins=bins, hue=hue, kde=True, ax=ax)
            ax.set_title(f"Distribution of {col}")

    elif plot_type == "Count Plot / Bar Chart":
        col = st.selectbox("Column", list(data.columns))
        hue = st.selectbox("Optional hue", [None] + [c for c in data.columns if data[c].nunique() <= 6 and c != col])
        top_vals = plot_df[col].value_counts().head(20).index
        sub = plot_df[plot_df[col].isin(top_vals)]
        sns.countplot(data=sub, x=col, hue=hue, ax=ax)
        ax.set_title(f"Count Plot of {col}")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    elif plot_type == "Pie Chart":
        col = st.selectbox("Column", list(data.columns))
        counts = plot_df[col].value_counts().head(10)
        ax.pie(counts.values, labels=counts.index.astype(str), autopct="%1.1f%%", startangle=90)
        ax.set_title(f"Proportion of {col}")

    elif plot_type == "Box Plot":
        if not num_cols:
            valid_plot = False
        else:
            y_col = st.selectbox("Numeric column (Y)", num_cols)
            x_col = st.selectbox("Optional group (X)", [None] + [c for c in data.columns if data[c].nunique() <= 10])
            sns.boxplot(data=plot_df, x=x_col, y=y_col, ax=ax)
            ax.set_title(f"Box Plot of {y_col}" + (f" by {x_col}" if x_col else ""))

    elif plot_type == "Violin Plot":
        if not num_cols:
            valid_plot = False
        else:
            y_col = st.selectbox("Numeric column (Y)", num_cols)
            x_col = st.selectbox("Optional group (X)", [None] + [c for c in data.columns if data[c].nunique() <= 10])
            sns.violinplot(data=plot_df, x=x_col, y=y_col, ax=ax)
            ax.set_title(f"Violin Plot of {y_col}" + (f" by {x_col}" if x_col else ""))

    elif plot_type == "Scatter Plot":
        if len(num_cols) < 2:
            valid_plot = False
        else:
            x_col = st.selectbox("X column", num_cols, index=0)
            y_col = st.selectbox("Y column", num_cols, index=1)
            hue = st.selectbox("Optional hue", [None] + [c for c in data.columns if data[c].nunique() <= 6])
            sns.scatterplot(data=plot_df, x=x_col, y=y_col, hue=hue, alpha=0.5, s=18, ax=ax)
            ax.set_title(f"{y_col} vs {x_col}")

    elif plot_type == "Line Chart":
        if len(num_cols) < 1:
            valid_plot = False
        else:
            x_col = st.selectbox("X column (grouped mean)", list(data.columns))
            y_col = st.selectbox("Y numeric column", num_cols)
            line_data = plot_df.groupby(x_col)[y_col].mean().reset_index().head(50)
            ax.plot(line_data[x_col].astype(str), line_data[y_col], marker="o")
            ax.set_title(f"Mean {y_col} by {x_col}")
            ax.set_xlabel(x_col)
            ax.set_ylabel(f"Mean {y_col}")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    elif plot_type == "Correlation Heatmap":
        if len(num_cols) < 2:
            valid_plot = False
        else:
            selected = st.multiselect("Columns", num_cols, default=num_cols[: min(22, len(num_cols))])
            if len(selected) >= 2:
                fig.set_size_inches(max(8, len(selected) * 0.45), max(6, len(selected) * 0.38))
                corr = plot_df[selected].corr()
                sns.heatmap(corr, annot=len(selected) <= 14, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
                ax.set_title("Correlation Heatmap")
            else:
                valid_plot = False

    if valid_plot:
        st.pyplot(fig)
        st.download_button(
            "Download Chart as PNG",
            data=fig_to_png_bytes(fig),
            file_name=f"{plot_type.lower().replace(' ', '_')}.png",
            mime="image/png",
        )
    else:
        st.warning("Not enough suitable numeric columns for this chart.")
    plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Data Preprocessing
# ---------------------------------------------------------------------------

elif page == "6. Data Preprocessing":
    st.title("⚙️ Data Preprocessing & Feature Engineering")

    st.subheader("1. Automated Feature Engineering (Diabetes BRFSS2015 Bonus)")
    st.write(
        "Automatically creates domain-relevant features when applicable (`BMI_Category`, "
        "`Risk_Factor_Count`, `Health_Burden_Score`, `Age_x_BMI`, `Healthy_Lifestyle_Score`)."
    )
    if st.button("Apply Automated Feature Engineering"):
        eng_df, added = engineer_diabetes_features(data)
        if added:
            st.session_state.data = eng_df
            st.session_state.cleaning_log.append(f"Engineered features: {added}")
            st.success(f"Added {len(added)} new feature(s): {added}")
            st.rerun()
        else:
            st.info("No new applicable features were found to add (they may already exist or dataset has different columns).")

    st.divider()
    st.subheader("2. Encode Categorical Columns")
    num_cols, cat_cols = split_column_types(data)
    if not cat_cols:
        st.success("All columns are currently numeric and ready for modeling!")
    else:
        nom_cols = st.multiselect("Nominal columns (One-Hot Encoding)", cat_cols)
        ord_cols = st.multiselect("Ordinal columns (Ordered Label Encoding)", [c for c in cat_cols if c not in nom_cols])
        orders = {}
        for col in ord_cols:
            vals = sorted(data[col].dropna().astype(str).unique())
            orders[col] = st.multiselect(f"Order for `{col}` (lowest → highest)", vals, default=vals)
        if st.button("Encode Selected Columns"):
            updated = data.copy()
            for col, order in orders.items():
                updated[col] = pd.Categorical(updated[col].astype(str), categories=order, ordered=True).codes
            if nom_cols:
                updated = pd.get_dummies(updated, columns=nom_cols, drop_first=True, dtype=int)
            st.session_state.data = updated
            st.session_state.cleaning_log.append(f"Encoded nominal={nom_cols}, ordinal={ord_cols}.")
            st.rerun()

# ---------------------------------------------------------------------------
# 7. Machine Learning & Ensemble Learning
# ---------------------------------------------------------------------------

elif page == "7. Machine Learning & Ensembles":
    st.title("🤖 Machine Learning & Ensemble Learning")
    num_cols, cat_cols = split_column_types(data)

    # Smart default target for Diabetes dataset
    default_target_idx = 0
    for candidate in ["Diabetes_binary", "Outcome", "target", "Target"]:
        if candidate in data.columns:
            default_target_idx = list(data.columns).index(candidate)
            break

    target = st.selectbox("Select Target Column", list(data.columns), index=default_target_idx)
    available_features = [c for c in data.columns if c != target]
    features = st.multiselect("Select Feature Columns", available_features, default=available_features)

    if not features:
        st.warning("Select at least one feature column.")
        st.stop()
    if data[features + [target]].isna().any().any():
        st.warning("Selected columns still contain missing values. Clean them in Section 3 first.")
        st.stop()
    if not all(pd.api.types.is_numeric_dtype(data[c]) for c in features):
        st.warning("All feature columns must be numeric. Encode categorical columns in Section 6 first.")
        st.stop()

    # Raw columns a user must type in when predicting vs. engineered features the app computes itself
    input_features, derived_features = plan_prediction_inputs(features, list(data.columns))

    auto_reg = pd.api.types.is_numeric_dtype(data[target]) and data[target].nunique() > 10
    problem = st.selectbox("Problem Type", ["Classification", "Regression"], index=1 if auto_reg else 0)

    # Leakage warning
    if pd.api.types.is_numeric_dtype(data[target]):
        corr = data[features].corrwith(data[target]).abs()
        high_corr = list(corr[corr > 0.95].index)
        if high_corr:
            st.warning(f"Potential target leakage (|corr| > 0.95): {high_corr}")

    # Class balance display
    if problem == "Classification":
        vc = data[target].value_counts()
        st.caption("Target distribution: " + ", ".join([f"{k}: {v:,} ({v/len(data)*100:.1f}%)" for k, v in vc.items()]))

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    max_sample = len(data)
    default_sample = min(20000, max_sample)
    sample_rows = c1.number_input("Sample rows (speed vs size)", min(100, max_sample), max_sample, default_sample)
    train_pct = c2.slider("Train %", 50, 90, 80)
    scaler_name = c3.selectbox("Feature Scaling (fit on train only)", ["StandardScaler", "MinMaxScaler", "None"])
    k_features = c4.slider("Top K features (SelectKBest)", 1, len(features), len(features))

    imbalance_options = ["None", "Class Weight (balanced)", "Random Undersampling", "Random Oversampling"]
    if HAS_IMBLEARN:
        imbalance_options.append("SMOTEENN")

    b1, b2, b3 = st.columns(3)
    imbalance_strategy = b1.selectbox("Class Imbalance Strategy", imbalance_options, index=1 if problem == "Classification" else 0)
    threshold = b2.slider("Decision Threshold (Binary Clf)", 0.10, 0.90, 0.50, 0.05)
    run_cv = b3.checkbox("Run 5-Fold Stratified CV (for single model)")

    # Prepare split strictly before any scaling/selection/resampling
    model_data = data.sample(n=int(sample_rows), random_state=42) if int(sample_rows) < len(data) else data
    X = model_data[features].copy()
    y_raw = model_data[target].copy()
    label_encoder = None
    if problem == "Classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw)
    else:
        y = y_raw.to_numpy(dtype=float)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        train_size=train_pct / 100.0,
        random_state=42,
        stratify=y if problem == "Classification" else None,
    )

    # Fit scaler on training split only
    scaler = None
    if scaler_name == "StandardScaler":
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train_raw)
        X_test_s = scaler.transform(X_test_raw)
    elif scaler_name == "MinMaxScaler":
        scaler = MinMaxScaler()
        X_train_s = scaler.fit_transform(X_train_raw)
        X_test_s = scaler.transform(X_test_raw)
    else:
        X_train_s = X_train_raw.to_numpy()
        X_test_s = X_test_raw.to_numpy()

    # Fit feature selector on training split only
    score_func = f_classif if problem == "Classification" else f_regression
    selector = None
    if k_features < len(features):
        selector = SelectKBest(score_func, k=k_features)
        X_train_sel = selector.fit_transform(X_train_s, y_train)
        X_test_sel = selector.transform(X_test_s)
        selected_features = list(np.array(features)[selector.get_support()])
    else:
        X_train_sel, X_test_sel = X_train_s, X_test_s
        selected_features = list(features)

    # Resample training data only
    use_cw = problem == "Classification" and imbalance_strategy == "Class Weight (balanced)"
    resample_name = imbalance_strategy if imbalance_strategy in {"Random Undersampling", "Random Oversampling", "SMOTEENN"} else "None"

    if problem == "Classification":
        models_dict = get_classification_models(random_state=42, use_class_weight=use_cw)
    else:
        models_dict = get_regression_models(random_state=42)

    tab_compare, tab_single, tab_predict = st.tabs(
        ["🏆 Compare All Models", "🎯 Train Single Model", "🩺 Predict (New Patient / Batch)"]
    )

    # ---- Compare All Models Tab ----
    with tab_compare:
        default_models = [
            m
            for m in [
                "Logistic Regression",
                "KNN",
                "Naive Bayes",
                "Decision Tree",
                "Random Forest",
                "Extra Trees",
                "AdaBoost",
                "Gradient Boosting",
                "Hist Gradient Boosting",
                "XGBoost",
                "Voting Ensemble (Soft)",
                "Stacking Ensemble",
            ]
            if m in models_dict
        ]
        if problem == "Regression":
            default_models = list(models_dict.keys())[:7]

        selected_models = st.multiselect(
            "Models to compare (SVM is slower on >10k rows)",
            list(models_dict.keys()),
            default=default_models,
        )

        if st.button("Run Model Comparison", type="primary") and selected_models:
            X_fit, y_fit = resample_training_data(X_train_sel, y_train, resample_name, random_state=42)
            rows_out = []
            roc_curves = {}
            best_score = -1e9
            best_name = None
            best_model_obj = None

            prog = st.progress(0)
            status = st.empty()

            for i, name in enumerate(selected_models):
                status.info(f"Training **{name}** ({i + 1}/{len(selected_models)})...")
                clf = clone(models_dict[name])
                t0 = time.time()
                clf.fit(X_fit, y_fit)
                elapsed = time.time() - t0

                if problem == "Classification":
                    ev = evaluate_classification(clf, X_test_sel, y_test, threshold=threshold)
                    rows_out.append(
                        {
                            "Model": name,
                            "Type": MODEL_CATEGORIES.get(name, "Other"),
                            "Accuracy": round(ev["accuracy"], 4),
                            "Precision": round(ev["precision"], 4),
                            "Recall": round(ev["recall"], 4),
                            "F1-Score": round(ev["f1"], 4),
                            "ROC-AUC": round(ev["roc_auc"], 4) if not np.isnan(ev["roc_auc"]) else np.nan,
                            "Train Time (s)": round(elapsed, 2),
                        }
                    )
                    if ev["roc_curve"] is not None:
                        roc_curves[name] = (ev["roc_curve"], ev["roc_auc"])
                    rank_metric = ev["roc_auc"] if not np.isnan(ev["roc_auc"]) else ev["f1"]
                else:
                    preds = clf.predict(X_test_sel)
                    r2 = r2_score(y_test, preds)
                    rows_out.append(
                        {
                            "Model": name,
                            "R2": round(r2, 4),
                            "MAE": round(mean_absolute_error(y_test, preds), 4),
                            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
                            "Train Time (s)": round(elapsed, 2),
                        }
                    )
                    rank_metric = r2

                if rank_metric > best_score:
                    best_score = rank_metric
                    best_name = name
                    best_model_obj = clf

                prog.progress((i + 1) / len(selected_models))

            status.success(f"Completed! Best model: **{best_name}**")
            comp_df = pd.DataFrame(rows_out)
            sort_col = "ROC-AUC" if problem == "Classification" else "R2"
            if sort_col in comp_df.columns:
                comp_df = comp_df.sort_values(sort_col, ascending=False, na_position="last").reset_index(drop=True)

            st.session_state.comparison_df = comp_df
            st.session_state.roc_curves = roc_curves
            st.session_state.best_model_name = best_name
            st.session_state.trained_bundle = {
                "model_name": best_name,
                "model": best_model_obj,
                "scaler": scaler,
                "selector": selector,
                "features": features,
                "selected_features": selected_features,
                "label_encoder": label_encoder,
                "problem": problem,
                "target": target,
                "threshold": threshold,
                "input_features": input_features,
                "derived_features": derived_features,
            }

        if st.session_state.get("comparison_df") is not None:
            comp_df = st.session_state.comparison_df
            st.dataframe(comp_df, use_container_width=True)

            # Bar chart comparing F1 & ROC-AUC
            metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"] if c in comp_df.columns]
            if metric_cols:
                fig, ax = plt.subplots(figsize=(9, 4.5))
                plot_m = comp_df.set_index("Model")[metric_cols]
                plot_m.plot(kind="bar", ax=ax)
                ax.set_ylim(0, 1.05)
                ax.set_title("Model Performance Comparison (Individual vs Ensemble)")
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
                ax.legend(loc="lower right", ncol=3, fontsize=8)
                st.pyplot(fig)
                plt.close(fig)

            roc_curves = st.session_state.get("roc_curves", {})
            if roc_curves:
                fig, ax = plt.subplots(figsize=(7.5, 5))
                for m_name, ((fpr, tpr), auc_val) in roc_curves.items():
                    ax.plot(fpr, tpr, label=f"{m_name} (AUC = {auc_val:.3f})")
                ax.plot([0, 1], [0, 1], "k--", linewidth=1)
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curves Comparison")
                ax.legend(loc="lower right", fontsize=8)
                st.pyplot(fig)
                plt.close(fig)

    # ---- Single Model Tab ----
    with tab_single:
        algo_name = st.selectbox("Choose Algorithm", list(models_dict.keys()))
        if st.button("Train Selected Model"):
            X_fit, y_fit = resample_training_data(X_train_sel, y_train, resample_name, random_state=42)
            clf = clone(models_dict[algo_name])
            t0 = time.time()
            clf.fit(X_fit, y_fit)
            elapsed = time.time() - t0

            st.success(f"Trained **{algo_name}** in {elapsed:.2f}s (train rows: {len(y_fit):,})")

            if problem == "Classification":
                ev = evaluate_classification(clf, X_test_sel, y_test, threshold=threshold)
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Accuracy", f"{ev['accuracy']:.4f}")
                m2.metric("Precision", f"{ev['precision']:.4f}")
                m3.metric("Recall", f"{ev['recall']:.4f}")
                m4.metric("F1-Score", f"{ev['f1']:.4f}")
                m5.metric("ROC-AUC", f"{ev['roc_auc']:.4f}" if not np.isnan(ev["roc_auc"]) else "N/A")

                left, right = st.columns(2)
                with left:
                    fig, ax = plt.subplots(figsize=(4.5, 3.8))
                    sns.heatmap(ev["confusion_matrix"], annot=True, fmt="d", cmap="Blues", ax=ax)
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    ax.set_title(f"Confusion Matrix — {algo_name}")
                    st.pyplot(fig)
                    plt.close(fig)
                with right:
                    if ev["roc_curve"] is not None:
                        fpr, tpr = ev["roc_curve"]
                        fig, ax = plt.subplots(figsize=(4.5, 3.8))
                        ax.plot(fpr, tpr, label=f"AUC = {ev['roc_auc']:.4f}")
                        ax.plot([0, 1], [0, 1], "k--")
                        ax.set_xlabel("FPR")
                        ax.set_ylabel("TPR")
                        ax.set_title("ROC Curve")
                        ax.legend(loc="lower right")
                        st.pyplot(fig)
                        plt.close(fig)

                st.text(ev["report"])
                if run_cv:
                    steps = []
                    if scaler_name == "StandardScaler":
                        steps.append(("scale", StandardScaler()))
                    elif scaler_name == "MinMaxScaler":
                        steps.append(("scale", MinMaxScaler()))
                    if k_features < len(features):
                        steps.append(("select", SelectKBest(f_classif, k=k_features)))
                    steps.append(("model", clone(models_dict[algo_name])))
                    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                    scores = cross_val_score(Pipeline(steps), X_train_raw, y_train, cv=cv, scoring="roc_auc" if len(np.unique(y_train)) == 2 else "accuracy")
                    st.write(f"**5-Fold CV Scores:** {np.round(scores, 4)} | **Mean:** {scores.mean():.4f} ± {scores.std():.4f}")
            else:
                preds = clf.predict(X_test_sel)
                m1, m2, m3 = st.columns(3)
                m1.metric("R2", f"{r2_score(y_test, preds):.4f}")
                m2.metric("MAE", f"{mean_absolute_error(y_test, preds):.4f}")
                m3.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, preds)):.4f}")

            imp = get_feature_importance(clf, selected_features)
            if imp is not None:
                fig, ax = plt.subplots(figsize=(7, 4.2))
                imp.head(15).sort_values().plot(kind="barh", ax=ax, color="#2b6cb0")
                ax.set_title(f"Top Feature Importance — {algo_name}")
                st.pyplot(fig)
                plt.close(fig)

            # Save as active trained model
            st.session_state.trained_bundle = {
                "model_name": algo_name,
                "model": clf,
                "scaler": scaler,
                "selector": selector,
                "features": features,
                "selected_features": selected_features,
                "label_encoder": label_encoder,
                "problem": problem,
                "target": target,
                "threshold": threshold,
                "input_features": input_features,
                "derived_features": derived_features,
            }

    # ---- Interactive Prediction Tab ----
    with tab_predict:
        # Option to skip training: use the model bundle saved by the notebook (if its file sits next to app.py)
        pretrained_path = next((p for p in PRETRAINED_CANDIDATES if os.path.exists(p)), None)
        if pretrained_path is not None:
            st.caption(f"Pre-trained model file found: `{os.path.basename(pretrained_path)}` (saved by the notebook).")
            if st.button("Use pre-trained model (no training needed)"):
                try:
                    st.session_state.trained_bundle = load_pretrained_bundle(pretrained_path, list(data.columns))
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not load the pre-trained model: {e}")

        bundle = st.session_state.get("trained_bundle")
        if bundle is None:
            st.info("Train a model (or run Model Comparison) first to unlock live predictions.")
        else:
            st.success(f"Active model for prediction: **{bundle['model_name']}** (target: `{bundle['target']}`)")
            # Raw columns to ask for; engineered features are computed from them automatically
            bundle_inputs = bundle.get("input_features", bundle["features"])
            bundle_derived = bundle.get("derived_features", [])
            if bundle_derived:
                st.caption(
                    "These model features are computed automatically from the values you enter: "
                    + ", ".join(f"`{f}`" for f in bundle_derived)
                )
            pred_mode = st.radio("Prediction mode", ["Single Record Form", "Batch Upload (CSV/Excel)"], horizontal=True)

            if pred_mode == "Single Record Form":
                input_vals = {}
                cols = st.columns(3)
                for idx, feat in enumerate(bundle_inputs):
                    with cols[idx % 3]:
                        col_data = data[feat] if feat in data.columns else None
                        if (
                            col_data is not None
                            and col_data.nunique() <= 2
                            and set(col_data.dropna().unique()).issubset({0, 1, 0.0, 1.0})
                        ):
                            input_vals[feat] = float(st.selectbox(feat, [0, 1], index=0, key=f"pred_{feat}"))
                        else:
                            default_v = float(col_data.median()) if col_data is not None else 0.0
                            input_vals[feat] = float(
                                st.number_input(feat, value=default_v, key=f"pred_{feat}")
                            )

                if st.button("Predict", type="primary"):
                    X_in = derive_model_features(pd.DataFrame([input_vals]), bundle["features"])
                    X_p = bundle["scaler"].transform(X_in) if bundle["scaler"] is not None else X_in.to_numpy()
                    if bundle["selector"] is not None:
                        X_p = bundle["selector"].transform(X_p)
                    model = bundle["model"]
                    if bundle["problem"] == "Classification":
                        if hasattr(model, "predict_proba") and len(bundle["label_encoder"].classes_) == 2:
                            prob = float(model.predict_proba(X_p)[0, 1])
                            pred_cls = int(prob >= bundle["threshold"])
                            label = bundle["label_encoder"].inverse_transform([pred_cls])[0]
                            st.metric("Prediction Probability (Positive Class)", f"{prob * 100:.2f}%")
                            if pred_cls == 1:
                                st.error(f"Predicted Class: **{label}** (Higher Risk)")
                            else:
                                st.success(f"Predicted Class: **{label}** (Lower Risk)")
                        else:
                            pred_cls = int(model.predict(X_p)[0])
                            label = bundle["label_encoder"].inverse_transform([pred_cls])[0]
                            st.info(f"Predicted Class: **{label}**")
                    else:
                        val = float(model.predict(X_p)[0])
                        st.metric("Predicted Value", f"{val:.4f}")
            else:
                batch_file = st.file_uploader("Upload new data for batch prediction", type=["csv", "xlsx", "xls"] if HAS_OPENPYXL else ["csv"], key="batch_pred")
                if batch_file is not None:
                    b_df = load_dataset(batch_file)
                    missing_req = [c for c in bundle_inputs if c not in b_df.columns]
                    if missing_req:
                        st.error(f"Uploaded file is missing required columns: {missing_req}")
                    else:
                        X_in = derive_model_features(b_df[bundle_inputs].copy(), bundle["features"])
                        X_p = bundle["scaler"].transform(X_in) if bundle["scaler"] is not None else X_in.to_numpy()
                        if bundle["selector"] is not None:
                            X_p = bundle["selector"].transform(X_p)
                        model = bundle["model"]
                        out_df = b_df.copy()
                        if bundle["problem"] == "Classification":
                            if hasattr(model, "predict_proba") and len(bundle["label_encoder"].classes_) == 2:
                                probs = model.predict_proba(X_p)[:, 1]
                                preds = (probs >= bundle["threshold"]).astype(int)
                                out_df["Prediction_Probability"] = np.round(probs, 4)
                            else:
                                preds = model.predict(X_p)
                            out_df["Predicted_Class"] = bundle["label_encoder"].inverse_transform(preds)
                        else:
                            out_df["Predicted_Value"] = model.predict(X_p)
                        st.dataframe(out_df.head(20), use_container_width=True)
                        st.download_button(
                            "Download Predictions CSV",
                            out_df.to_csv(index=False),
                            "batch_predictions.csv",
                            "text/csv",
                        )

# ---------------------------------------------------------------------------
# 8. Export & Reports
# ---------------------------------------------------------------------------

elif page == "8. Export & Reports":
    st.title("💾 Export Data, Models & Reports")
    quality = compute_data_quality_report(data)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Download Dataset")
        st.download_button(
            "Download Cleaned Dataset (CSV)",
            data.to_csv(index=False),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
        )
        if HAS_OPENPYXL:
            xl_buf = io.BytesIO()
            data.to_excel(xl_buf, index=False)
            xl_buf.seek(0)
            st.download_button(
                "Download Cleaned Dataset (Excel)",
                data=xl_buf.getvalue(),
                file_name="cleaned_dataset.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        else:
            st.caption("Install `openpyxl` to enable Excel export.")

    with c2:
        st.subheader("Download Model & Results")
        if st.session_state.get("comparison_df") is not None:
            st.download_button(
                "Download Model Comparison (CSV)",
                st.session_state.comparison_df.to_csv(index=False),
                file_name="model_comparison.csv",
                mime="text/csv",
            )
        else:
            st.caption("Run Model Comparison in Section 7 to export metrics.")

        if st.session_state.get("trained_bundle") is not None:
            b = st.session_state.trained_bundle
            st.download_button(
                f"Download Trained Model ({b['model_name']}.joblib)",
                data=make_model_bundle_bytes(b),
                file_name=f"{b['model_name'].lower().replace(' ', '_')}_bundle.joblib",
                mime="application/octet-stream",
            )
        else:
            st.caption("Train a model in Section 7 to download the saved `.joblib` artifact.")

    st.divider()
    st.subheader("Automatic Analysis & Data Quality Report")
    report_md = build_markdown_report(
        dataset_name=file_name,
        quality=quality,
        cleaning_log=st.session_state.cleaning_log,
        comparison_df=st.session_state.get("comparison_df"),
        best_model_name=st.session_state.get("best_model_name"),
    )
    st.download_button(
        "Download Report (Markdown)",
        data=report_md,
        file_name="analysis_report.md",
        mime="text/markdown",
    )
    with st.expander("Preview Generated Report", expanded=True):
        st.markdown(report_md)
