import pandas as pd
from sklearn.model_selection import train_test_split

class DataSplitter:
    def __init__(self, df, target='cost_class', drop_columns=None):
        """
        df: DataFrame
        target: اسم العمود الهدف
        drop_columns: قائمة أعمدة إضافية لحذفها أثناء تقسيم البيانات
        """
        self.df = df.copy()
        self.target = target
        self.drop_columns = drop_columns if drop_columns else []

    def split(self, test_size=0.2, random_state=42):
        # فصل الميزات والفئة
        X = self.df.drop(columns=[self.target] + self.drop_columns)
        y = self.df[self.target]

        # تحويل الأعمدة النصية إلى dummy variables
        X = pd.get_dummies(X, drop_first=True)

        # تقسيم البيانات
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        return X_train, X_test, y_train, y_test
