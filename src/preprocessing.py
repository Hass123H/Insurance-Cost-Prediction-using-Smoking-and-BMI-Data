# src/preprocessing.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==============================
# Missing Values Analysis
# ==============================القيم المفقودة
def check_null_values(df):
    """
    Analyze missing values in the dataset
    """
    print("\n[Preprocessing] CHECKING MISSING VALUES")

    null_counts = df.isnull().sum()
    null_percentage = (null_counts / len(df)) * 100

    null_info = pd.DataFrame({
        'Null Count': null_counts,
        'Null Percentage (%)': null_percentage
    })

    null_info = null_info[null_info['Null Count'] > 0]

    if null_info.empty:
        print("[Preprocessing] No missing values found.")
    else:
        print(null_info)

    return null_info


# ==============================
# Outlier Detection (Visualization)
# ==============================
def plot_outliers(df, stage=""):
    """
    Visualize outliers using boxplots
    """
    print(f"\n[Preprocessing] OUTLIER VISUALIZATION {stage}")

    numeric_cols = df.select_dtypes(include='number').columns

    for col in numeric_cols:
        plt.figure(figsize=(7, 3))
        sns.boxplot(x=df[col])
        plt.title(f"{col} - Outliers {stage}")
        plt.grid(True)
        plt.tight_layout()
        plt.show()


# ==============================
# Outlier Handling using IQR
# ==============================
def handle_outliers_iqr(df, column):
    """
    Handle outliers using IQR method
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
# معالجة القيم المتطرفة عن طريق القص
    df[column] = df[column].clip(lower=lower_bound, upper=upper_bound)
    return df


# ==============================
# Data Balance Analysis
# ==============================
def check_data_balance(df, column):
    """
    Check class balance for categorical features
    """
    print(f"\n[Preprocessing] DATA BALANCE CHECK FOR '{column}'")
    print(df[column].value_counts())

    df[column].value_counts().plot(
        kind='bar',
        title=f"Class Distribution of {column}"
    )
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ==============================
# Feature Distribution Visualization
# ==============================
def plot_bar_for_all_columns(df):
    """
    Visualize distributions for all features
    """
    print("\n[Preprocessing] FEATURE DISTRIBUTION VISUALIZATION")

    for col in df.columns:
        plt.figure(figsize=(7, 4))

        if df[col].dtype == 'object':
            df[col].value_counts().plot(kind='bar')
        else:
            sns.histplot(df[col], kde=True)

        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.grid(True)
        plt.tight_layout()
        plt.show()


# ==============================
# Target Categorization
# ==============================
def categorize_target(df, target_column='charges', bins=4, labels=None):
    """
    Convert continuous target variable into categorical classes
    """
    print(f"\n[Preprocessing] TARGET CATEGORIZATION ({bins} CLASSES)")

    if labels is None:
        labels = [f'Group{i+1}' for i in range(bins)]

    df[f'{target_column}_class'] = pd.qcut(
        df[target_column],
        q=bins,
        labels=labels
    )

    print(df[f'{target_column}_class'].value_counts())

    return df
