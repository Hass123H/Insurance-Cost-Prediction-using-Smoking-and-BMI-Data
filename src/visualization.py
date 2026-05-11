# src/visualization.py

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


# ==============================
# لاحظات عامة حول الرسوم البيانية
# - الرسوم البيانية مهمة لفهم البيانات بشكل أفضل واكتشاف الأنماط والعلاقات بين المتغيرات.
# - يجب اختيار نوع الرسم البياني المناسب لنوع البيانات (عددية أو فئوية
# ==============================
def plot_scatter(df, x_col, y_col, title='', xlabel='', ylabel=''):
    print(f"\n[Visualization] SCATTER PLOT: {x_col} vs {y_col}")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=df[x_col], y=df[y_col])
    plt.title(title or f"{x_col} vs {y_col}")
    plt.xlabel(xlabel or x_col)
    plt.ylabel(ylabel or y_col)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ==============================
# Histogram Plot
# ==============================
def plot_histogram(df, col, title='', xlabel='', ylabel='Frequency'):
    print(f"\n[Visualization] HISTOGRAM FOR FEATURE: {col}")

    plt.figure(figsize=(8, 5))
    sns.histplot(df[col], kde=True)
    plt.title(title or f"Distribution of {col}")
    plt.xlabel(xlabel or col)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ==============================
# Feature Impact Analysis
# ==============================
def feature_impact(df, target='charges_class'):
    """
    Analyze the impact of features on the target variable
    """
    print("\n[Visualization] FEATURE IMPACT ANALYSIS")
    print("=" * 60)

    # ===== Numerical Features =====
    numeric_features = df.select_dtypes(include=np.number).columns.tolist()
    if target in numeric_features:
        numeric_features.remove(target)

    print("\n[Visualization] NUMERICAL FEATURES IMPACT")

    for col in numeric_features:
        print(f"\n[Feature Impact] {col}")
        print(df.groupby(target)[col].mean())

        plt.figure(figsize=(7, 4))
        sns.boxplot(x=target, y=col, data=df)
        plt.title(f"{col} Distribution Across {target} Classes")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # ===== Categorical Features =====
    categorical_features = df.select_dtypes(include='object').columns.tolist()
    if target in categorical_features:
        categorical_features.remove(target)

    print("\n[Visualization] CATEGORICAL FEATURES IMPACT")

    for col in categorical_features:
        print(f"\n[Feature Impact] {col}")
        print(pd.crosstab(df[col], df[target]))

        plt.figure(figsize=(7, 4))
        sns.countplot(x=target, hue=col, data=df)
        plt.title(f"{col} vs {target}")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
