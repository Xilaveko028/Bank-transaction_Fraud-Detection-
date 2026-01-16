from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest

def logistic_regression_pipeline(num_features, cat_features):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    pipeline = Pipeline(
        steps= [
            ("preprocessing", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced"))
        ]
    )

    return pipeline

def random_forest_pipeline(num_features, cat_features):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    pipeline = Pipeline(
        steps= [
            ("preprocess", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators= 300,
                max_depth=15,
                class_weight="balanced",
                random_state=42
            ))
        ]
    )

    return pipeline

def isolation_forest_pipeline(num_features, cat_features):
    pipeline = Pipeline(
        steps= [
            ("scaler", StandardScaler()),
            ("model", IsolationForest(
                n_estimators=300,
                contamination=0.05,
                random_state=42
            ))
        ]
    )

    return pipeline