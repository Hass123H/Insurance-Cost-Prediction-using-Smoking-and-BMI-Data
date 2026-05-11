import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score
)


class ModelTrainer:
    """
    This class is responsible for:
    - Splitting data
    - Training ML models
    - Evaluating model performance
    """

    def __init__(self, model_class, model_params=None, stage=""):
        self.model_class = model_class
        self.model_params = model_params if model_params else {}
        self.stage = stage  # BEFORE XGBOOST / AFTER XGBOOST
        self.model = None

    # ==============================
    # Data Splitting
    # ==============================
    def split_data(self, X, y, test_size=0.2, random_state=42):
        print(f"\n[ModelTrainer] Splitting data ({self.stage})")

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        print(f"[ModelTrainer] Train samples: {len(self.X_train)}")
        print(f"[ModelTrainer] Test samples : {len(self.X_test)}")

    # ==============================
    # Model Training
    # ==============================
    def train_model(self):
        model_name = self.model_class.__name__
        print(f"\n[ModelTrainer - {model_name}] TRAINING STARTED ({self.stage})")

        self.model = self.model_class(**self.model_params)
        self.model.fit(self.X_train, self.y_train)

        print(f"[ModelTrainer - {model_name}] TRAINING COMPLETED")

    # ==============================
    # Model Evaluation
    # ============================== 
    def evaluate_model(self):
        model_name = self.model_class.__name__
        print(f"\n[ModelTrainer - {model_name}] EVALUATION RESULTS ({self.stage})")
        print("-" * 60)

        y_pred = self.model.predict(self.X_test)

        # ===== Classification =====
        if self.y_test.dtype.kind in "iO":
            acc = accuracy_score(self.y_test, y_pred)

            print(f"Accuracy : {acc:.4f}\n")
            print("Classification Report:")
            print(classification_report(self.y_test, y_pred))

            print("Confusion Matrix:")
            print(confusion_matrix(self.y_test, y_pred))

        # ===== Regression =====
        else:
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = mse ** 0.5
            r2 = r2_score(self.y_test, y_pred)

            print(f"MSE  : {mse:.4f}")
            print(f"RMSE : {rmse:.4f}")
            print(f"R2   : {r2:.4f}")

        print("-" * 60)
