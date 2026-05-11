import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.data_loader import load_data
from src.preprocessing import (
    check_null_values,
    handle_outliers_iqr,
    plot_bar_for_all_columns,
    check_data_balance,
    categorize_target,
    plot_outliers
)
from src.model_training import ModelTrainer
from src.visualization import feature_impact
from src.xgboost_trainer import XGBoostTrainer

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


class InsuranceDataProcessor:
    """
    Main pipeline controller for the Insurance ML Project
    """

    def __init__(self):
        self.df = None
        self.selected_features = None

    # ==============================
    # STAGE 1: تحميل البيانات
    # ==============================
    def load_data(self):
        print("\n[InsuranceDataProcessor] STAGE 1: DATA LOADING")
        self.df = load_data()
        print("[InsuranceDataProcessor] Dataset Loaded Successfully")
        print(self.df.head())

    # ==============================
    # STAGE 2:معالجة البيانات (مع معالجة القيم المتطرفة) - STAGE 2
    # ==============================
    def preprocess(self):
        print("\n[InsuranceDataProcessor] STAGE 2: DATA PREPROCESSING")

        # Missing values
        check_null_values(self.df)

        # قبل تنظيف القيم المتطرفة
        plot_outliers(self.df, stage="BEFORE CLEANING")

        # Handle outliers
        for col in self.df.select_dtypes(include=['number']).columns:
            self.df = handle_outliers_iqr(self.df, col)

        # بعد تنظيف القيم المتطرفة
        plot_outliers(self.df, stage="AFTER CLEANING")

        # Target categorization
        self.df = categorize_target(self.df, target_column='charges', bins=4)

    # ==============================
    # STAGE 3: اختيار الميزات باستخدام XGBoost
    # ==============================
    def run_xgboost_feature_selection(self, top_n_features=8):
        print("\n[InsuranceDataProcessor] STAGE 3: FEATURE SELECTION USING XGBOOST")

        self.df['charges_class_numeric'] = self.df['charges_class'].cat.codes

        xgb_trainer = XGBoostTrainer(
            df=self.df,
            target_column='charges_class_numeric'
        )

        xgb_trainer.prepare_data()
        xgb_trainer.train()
        xgb_trainer.evaluate()

        importance_df = xgb_trainer.feature_importance()

        print("\n[InsuranceDataProcessor] XGBOOST FEATURE WEIGHTS")
        print(importance_df.head(top_n_features))

        self.selected_features = importance_df['Feature'].head(top_n_features).tolist()
        print(f"\n[InsuranceDataProcessor] Selected Top {top_n_features} Features:")
        print(self.selected_features)

    # ==============================
    # STAGE 4 & 5: تدريب النماذج قبل وبعد XGBoost
    # ==============================
    def train_model(self, model_class, algo_name, stage, model_params=None):
        print(f"\n[InsuranceDataProcessor] {stage}: TRAINING {algo_name}")

        model_params = model_params or {}

        X_all = pd.get_dummies(
            self.df.drop(columns=['charges', 'charges_class']),
            drop_first=True
        )

        # Use selected features if AFTER XGBoost
        if stage == "AFTER XGBOOST" and self.selected_features:
            selected = [f for f in self.selected_features if f in X_all.columns]
            X = X_all[selected]
        else:
            X = X_all

        y = self.df['charges_class']

        trainer = ModelTrainer(
            model_class=model_class,
            model_params=model_params,
            stage=stage
        )

        trainer.split_data(X, y)
        trainer.train_model()
        trainer.evaluate_model()

    # ==============================
    # Visualization
    # ==============================
    def visualize_data(self):
        print("\n[InsuranceDataProcessor] DATA VISUALIZATION & FEATURE IMPACT")

        plot_bar_for_all_columns(self.df)

        for col in self.df.columns:
            check_data_balance(self.df, col)

        feature_impact(self.df, target='charges_class')


# ==============================
# MAIN EXECUTION
# ==============================
def main():
    print("\n========== INSURANCE MEDICAL COST ANALYSIS PIPELINE ==========")

    processor = InsuranceDataProcessor()

    # Stage 1 & 2
    processor.load_data()
    processor.preprocess()

    # Visualization (EDA)
    processor.visualize_data()

    # Stage 4: BEFORE XGBoost
    processor.train_model(
        RandomForestClassifier,
        algo_name="Random Forest",
        stage="BEFORE XGBOOST"
    )

    processor.train_model(
        KNeighborsClassifier,
        algo_name="K-Nearest Neighbors",
        stage="BEFORE XGBOOST",
        model_params={'n_neighbors': 5}
    )

    # Stage 3
    processor.run_xgboost_feature_selection(top_n_features=8)

    # Stage 5: AFTER XGBoost
    processor.train_model(
        RandomForestClassifier,
        algo_name="Random Forest",
        stage="AFTER XGBOOST"
    )

    processor.train_model(
        KNeighborsClassifier,
        algo_name="K-Nearest Neighbors",
        stage="AFTER XGBOOST",
        model_params={'n_neighbors': 5}
    )

    print("\n========== PIPELINE EXECUTION COMPLETED SUCCESSFULLY ==========")


if __name__ == "__main__":
    main()
