# 59491927-8ede-45bd-97e0-c3596d93fb13
# Predict music track popularity using audio features and metadata via regression models.
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from mlab.svm._svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import gzip


# -------------------------
# Median Imputer
# -------------------------

class MedianImputer:
    def __init__(self):
        self.medians_ = {}

    def fit(self, X):
        for col in X.columns:
            self.medians_[col] = X[col].median()
        return self

    def transform(self, X):
        X_copy = X.copy()
        for col in X_copy.columns:
            X_copy[col] = X_copy[col].fillna(self.medians_[col])
        return X_copy


# -------------------------
# Numeric Feature Pipeline
# -------------------------

class NumericPipeline:
    """
    Manual numeric preprocessing pipeline:
    Median imputation -> scaling -> polynomial features
    """
    def __init__(self, degree=2):
        self.imputer = MedianImputer()
        self.scaler = StandardScaler()
        self.poly = PolynomialFeatures(degree=degree, include_bias=False)

        self.feature_names_in_ = None
        self.feature_names_out_ = None

    def fit(self, X):
        self.feature_names_in_ = X.columns.tolist()

        X_imputed = self.imputer.fit(X).transform(X)
        X_scaled = self.scaler.fit(X_imputed).transform(X_imputed)
        self.poly.fit(X_scaled)

        self.feature_names_out_ = self.poly.get_feature_names_out(self.feature_names_in_)
        return self

    def transform(self, X):
        X_imputed = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imputed)
        X_poly = self.poly.transform(X_scaled)
        return X_poly


# -------------------------
# Complete Pipeline
# -------------------------

class CompletePipeline:
    """
    Pipeline for numeric + categorical preprocessing and SVR modeling.
    """
    def __init__(self, num_features, cat_features):
        self.num_features = num_features
        self.cat_features = cat_features

        self.num_pipeline = NumericPipeline(degree=2)
        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.model = SVR(C=3, epsilon=0.01, max_iter=10000, random_state=42)

        self.final_feature_names_ = None

    def fit(self, X, y):
        X = add_interaction_features(X)

        # Numeric features
        X_num = X[self.num_features]
        X_num_trans = self.num_pipeline.fit(X_num).transform(X_num)
        num_feature_names = self.num_pipeline.feature_names_out_

        # Categorical features
        X_cat = X[self.cat_features].fillna('missing')
        self.ohe.fit(X_cat)
        cat_feature_names = self.ohe.get_feature_names_out(self.cat_features)

        # Combine feature names for reference
        self.final_feature_names_ = list(num_feature_names) + list(cat_feature_names)

        # Transform categorical data
        X_cat_enc = self.ohe.transform(X_cat)

        # Combine all features
        X_final = np.hstack([X_num_trans, X_cat_enc])

        # Train model
        self.model.fit(X_final, y)

        return self

    def transform(self, X):
        X = add_interaction_features(X)

        X_num = X[self.num_features]
        X_num_trans = self.num_pipeline.transform(X_num)

        X_cat = X[self.cat_features].fillna('missing')
        X_cat_enc = self.ohe.transform(X_cat)

        X_final = np.hstack([X_num_trans, X_cat_enc])
        return X_final

    def predict(self, X):
        X_final = self.transform(X)
        return self.model.predict(X_final)

    # Added get method to avoid AttributeError during evaluation
    def get(self, key, default=None):
        if key == 'model':
            return self.model
        if key == 'num_pipeline':
            return self.num_pipeline
        if key == 'ohe':
            return self.ohe
        if key == 'final_feature_names_':
            return self.final_feature_names_
        return default


# -------------------------
# Data Loading and Cleaning
# -------------------------

def load_and_clean_data(path):
    df = pd.read_parquet(path)

    # Convert explicit to int
    df["explicit"] = df["explicit"].astype(int)

    # Fill numeric missing with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Remove duplicates
    df = df.drop_duplicates()

    # Clip popularity
    df["popularity"] = df["popularity"].clip(1, 95)

    # Domain features
    df["is_acoustic"] = (df["acousticness"] > 0.7).astype(int)
    df["is_instrumental"] = (df["instrumentalness"] > 0.5).astype(int)

    # Log transform skewed features
    skew_cols = ["duration_ms", "speechiness", "instrumentalness", "album_popularity"]
    for col in skew_cols:
        if col in df.columns:
            df[col] = np.log1p(df[col])

    return df


def limit_genres(df, top_n=10):
    top_genres = df["track_genre"].value_counts().nlargest(top_n).index
    df["track_genre"] = df["track_genre"].where(df["track_genre"].isin(top_genres), "other")
    return df

def add_interaction_features(df):
    df = df.copy()
    df['energy_x_acousticness'] = df['energy'] * df['acousticness']
    df['energy_x_loudness'] = df['energy'] * df['loudness']
    df['valence_x_danceability'] = df['valence'] * df['danceability']
    df['loudness_x_acousticness'] = df['loudness'] * df['acousticness']
    return df


# -------------------------
# Evaluation Metrics
# -------------------------

def evaluate(y_true, y_pred, label=""):
    print(f"{label} MAE: {mean_absolute_error(y_true, y_pred):.4f}")
    print(f"{label} RMSE: {np.sqrt(mean_squared_error(y_true, y_pred)):.4f}")
    print(f"{label} R2: {r2_score(y_true, y_pred):.4f}")


# -------------------------
# Main Execution
# -------------------------

def main():
    train_df = load_and_clean_data("task2dataset/train.parquet")
    val_df = load_and_clean_data("task2dataset/validation.parquet")

    train_df = limit_genres(train_df)
    val_df = limit_genres(val_df)

    target = "popularity"
    drop_cols = ["track_id", "track_name", "album_name", "artists", "release_year", "Unnamed: 0"]
    drop_cols = [col for col in drop_cols if col in train_df.columns]

    X_train = train_df.drop(columns=[target] + drop_cols)
    y_train = train_df[target]

    X_val = val_df.drop(columns=[target] + drop_cols)
    y_val = val_df[target]

    num_feats = [
        "danceability", "energy", "valence", "acousticness", "instrumentalness", "loudness",
         "energy_x_acousticness", "energy_x_loudness", "valence_x_danceability", "loudness_x_acousticness"
    ]
    cat_feats = ["track_genre", "key", "mode", "time_signature", "explicit"]

    # Hyperparameter candidates
    C_values = [0.1, 1, 3, 10]
    epsilon_values = [0.001, 0.01, 0.1]
    degrees = [1, 2]

    best_rmse = float('inf')
    best_params = None
    best_pipeline = None

    print("Starting hyperparameter tuning...")

    for degree in degrees:
        for C in C_values:
            for epsilon in epsilon_values:
                pipeline = CompletePipeline(num_features=num_feats, cat_features=cat_feats)
                # Set polynomial degree for numeric pipeline
                pipeline.num_pipeline = NumericPipeline(degree=degree)
                # Set SVR params
                pipeline.model = SVR(C=C, epsilon=epsilon, max_iter=10000, random_state=42)

                # Train
                pipeline.fit(X_train, y_train)

                # Predict on validation
                y_val_pred = pipeline.predict(X_val)

                # Evaluate RMSE
                rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))

                print(f"Degree: {degree}, C: {C}, Epsilon: {epsilon}, Validation RMSE: {rmse:.4f}")

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_params = {'degree': degree, 'C': C, 'epsilon': epsilon}
                    best_pipeline = pipeline

    print(f"Best params: {best_params}, Best Validation RMSE: {best_rmse:.4f}")

    # Optionally evaluate best pipeline on train and val
    print("Evaluating best model performance on train and validation...")
    y_train_pred = best_pipeline.predict(X_train)
    y_val_pred = best_pipeline.predict(X_val)
    evaluate(y_train, y_train_pred, "Train")
    evaluate(y_val, y_val_pred, "Validation")

    # Save best pipeline
    with gzip.open("task2.pkl.gz", "wb") as f:
        pickle.dump(best_pipeline, f)

    print("Best pipeline saved as task2.pkl.gz")


if __name__ == "__main__":
    main()