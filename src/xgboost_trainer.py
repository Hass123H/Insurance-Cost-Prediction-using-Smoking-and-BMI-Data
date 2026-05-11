import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


class XGBoostTrainer:
    """
    This class is responsible for:
    - Training XGBoost for feature selection
    - Evaluating multiclass classification performance
    - Extracting feature importance and weights
    """

    def __init__(self, df, target_column='charges_class_numeric'):
        self.df = df
        self.target_column = target_column
        self.model = None
        self.features = None

    # ==============================
    #   تحضير البيانات (مع معالجة القيم المتطرفة) - STAGE 3   
    
    # ==============================
    def prepare_data(self):
        print("\n[XGBoostTrainer] DATA PREPARATION STARTED")

        X = self.df.drop(
            columns=['charges', 'charges_class', self.target_column],
            errors='ignore'
        )
        y = self.df[self.target_column]

        # One-Hot Encoding
        X = pd.get_dummies(X, drop_first=True)
        self.features = X.columns
        # فصل البيانات مع معالجة القيم المتطرفة عن طريق القص
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        print("[XGBoostTrainer] DATA PREPARATION COMPLETED")
        print(f"[XGBoostTrainer] Number of features: {X.shape[1]}")

    # ==============================
    # تدريب نموذج XGBoost لاختيار الميزات - STAGE 3
    # ==============================
    def train(self):
        print("\n[XGBoostTrainer] TRAINING STARTED (FEATURE SELECTION MODE)")

        self.model = xgb.XGBClassifier(
            n_estimators=100,
            random_state=42,
            eval_metric='mlogloss',
            use_label_encoder=False
        )

        self.model.fit(self.X_train, self.y_train)

        print("[XGBoostTrainer] TRAINING COMPLETED")

    # ==============================
    # تقييم أداء التصنيف المتعدد - STAGE 3
    # ==============================
    def evaluate(self):
        print("\n[XGBoostTrainer] MODEL EVALUATION")
        print("-" * 60)
    #التنبؤ بالفئة واستخراج تقرير التصنيف لتحليل الأداء 
        y_pred = self.model.predict(self.X_test)
        #حساب الدقة (accuracy) كنسبة صحيحة التنبؤات إلى إجمالي التنبؤات
        acc = accuracy_score(self.y_test, y_pred)

        print(f"Accuracy : {acc:.4f}")
        print("\nClassification Report:")
        #تقرير التصنيف يعطي نظرة شاملة على الأداء لكل فئة (precision, recall, f1-score) بالإضافة إلى المتوسطات العامة
        print(classification_report(self.y_test, y_pred))

        print("-" * 60)

    # ==============================
    # استخراج أهمية الميزات وأوزانها - STAGE 3
    #أهمية الـ Feature تعتمد على مدى مساهمته في تقليل الخطأ. 
    # ==============================
    def feature_importance(self):
        importance_df = pd.DataFrame({
            "Feature": self.features,
            "Importance": self.model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        # Calculate weight percentage
        importance_df["Weight (%)"] = (
            importance_df["Importance"] /
            importance_df["Importance"].sum()
        ) * 100

        return importance_df
