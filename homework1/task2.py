# b8e4d9f0-5e3b-4c7f-0f2e-9d4g6e0f3c8b
# !/usr/bin/env python3
# Description: This script builds a gender prediction model from names using linguistic features and historical usage.
# It includes data exploration, feature extraction, model training, evaluation, and bias-aware analysis

import re
import os
import sys
import gzip
import pickle
import pandas as pd
import numpy as np
from mlab.base import BaseClassifier
import math
from collections import defaultdict, Counter
from sklearn.metrics import accuracy_score

# === MLAB PATH SETUP ===
current_dir = os.path.dirname(__file__)
mlab_path = os.path.join(current_dir, 'mlab')
if mlab_path not in sys.path:
    sys.path.insert(0, mlab_path)

# Import mlab logistic regression
from mlab.regression._logistic import LogisticRegression as MLAbLogisticRegression

class MyLabelEncoder:
    def fit(self, y):
        self.classes_ = sorted(set(y))
        self.class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        self.index_to_class = {idx: label for idx, label in enumerate(self.classes_)}
        return self

    def transform(self, y):
        return np.array([self.class_to_index[label] for label in y])

    def inverse_transform(self, indices):
        return np.array([self.index_to_class[idx] for idx in indices])

    def fit_transform(self, y):
        return self.fit(y).transform(y)

class TextPreprocessor(BaseClassifier):
    def __init__(self):
        pass

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Clean the name: lowercase, remove non-letters, keep hyphens
        def clean_name(name):
            name = name.lower()
            name = re.sub(r"[^a-z\-]", "", name)
            return name

        # Add new features as additional columns, keep all original columns
        X['CleanName'] = X['Name'].astype(str).apply(clean_name)
        X['NameLength'] = X['CleanName'].apply(len)
        X['StartsWith'] = X['CleanName'].str[0].fillna('')
        X['EndsWith'] = X['CleanName'].str[-1].fillna('')
        X['HasHyphen'] = X['CleanName'].apply(lambda x: 1 if '-' in x else 0)

        # Return the full DataFrame with all original + new columns
        return X

    def fit_transform(self, X: pd.DataFrame, y=None):
        return self.fit(X, y).transform(X)


# === FEATURE EXTRACTOR ===
class FeatureExtractor(BaseClassifier):
    def __init__(self, max_features=5000, tfidf_max_features=1000):
        self.max_features = max_features
        self.tfidf_max_features = tfidf_max_features

    def _generate_ngrams(self, text):
        ngrams = []
        for n in range(2, 6):  # ngram_range=(2,5)
            ngrams.extend([text[i:i+n] for i in range(len(text) - n + 1)])
        return ngrams

    def _fit_custom_tfidf(self, texts):
        doc_freq = defaultdict(int)
        for text in texts:
            ngrams = set(self._generate_ngrams(text))
            for ngram in ngrams:
                doc_freq[ngram] += 1

        sorted_ngrams = sorted(doc_freq.items(), key=lambda x: -x[1])[:self.tfidf_max_features]
        self.vocab_ = {ngram: idx for idx, (ngram, _) in enumerate(sorted_ngrams)}
        self.idf_ = {ngram: math.log(len(texts) / (1 + freq)) for ngram, freq in sorted_ngrams}

    def _transform_custom_tfidf(self, texts):
        vectors = []
        for text in texts:
            tf = Counter(self._generate_ngrams(text))
            total_ngrams = sum(tf.values()) or 1
            vector = [0.0] * len(self.vocab_)
            for ngram, count in tf.items():
                if ngram in self.vocab_:
                    tfidf = (count / total_ngrams) * self.idf_[ngram]
                    vector[self.vocab_[ngram]] = tfidf
            vectors.append(vector)
        return np.array(vectors)

    def fit(self, X, y=None):
        df = X.copy()
        df['Name'] = df['Name'].astype(str).str.lower().str.replace(r'[^a-z]', '', regex=True)
        df['length'] = df['Name'].str.len()
        df['last_char'] = df['Name'].str[-1].fillna('')

        # Fit custom label encoder for last character
        last_chars = list(df['last_char'].astype(str).unique()) + ['<UNK>']
        self.last_char_to_index = {ch: i for i, ch in enumerate(sorted(set(last_chars)))}
        self.last_classes_ = set(self.last_char_to_index.keys())

        # Fit custom TF-IDF
        self._fit_custom_tfidf(df['Name'].fillna(''))
        return self

    def transform(self, X):
        df = X.copy()
        df['Name'] = df['Name'].astype(str).str.lower()
        df['length'] = df['Name'].str.len()
        df['last_char'] = df['Name'].str[-1].fillna('')

        # Encode last character feature
        last_chars = df['last_char'].astype(str).values
        last_char_enc = [self.last_char_to_index.get(ch, self.last_char_to_index['<UNK>']) for ch in last_chars]

        # Custom TF-IDF
        tfidf_feats = self._transform_custom_tfidf(df['Name'].fillna(''))

        # Combine features
        numeric = np.vstack([
            df['length'].values,
            last_char_enc,
            np.log1p(df['Count'].fillna(0)).values,
            np.log1p(df['Probability'].fillna(0.0)).values
        ]).T

        return np.hstack([numeric, tfidf_feats])

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


# === ALGORITHM WRAPPER ===
class MLAbAlgorithmWrapper(BaseClassifier):
    def __init__(self, **algorithm_params):
        self.algorithm_params = algorithm_params
        self.algorithm = None

    def fit(self, X, y=None):
        self.algorithm = MLAbLogisticRegression(**self.algorithm_params)
        self.algorithm.fit(X, y)

        # Patch for sklearn compatibility
        if not hasattr(self.algorithm, 'mean_'):
            self.algorithm.mean_ = np.zeros(X.shape[1])

        return self

    def predict(self, X):
        if self.algorithm is None:
            raise ValueError("Model must be fitted before predicting")
        return self.algorithm.predict(X)

    def predict_proba(self, X):
        if self.algorithm is None:
            raise ValueError("Model must be fitted before predicting")
        return self.algorithm.predict_proba(X)


# === COMPLETE PIPELINE ===
class CompletePipeline(BaseClassifier):
    def __init__(self, **params):
        self.text_preprocessor = TextPreprocessor()
        self.feature_pipeline = FeatureExtractor()
        self.classifier = MLAbAlgorithmWrapper(**params)
        self.label_encoder = MyLabelEncoder()

    def fit(self, X, y=None):
        # Preprocess text first
        X_proc = self.text_preprocessor.fit_transform(X)
        # Then extract features
        X_feat = self.feature_pipeline.fit_transform(X_proc)
        # Encode labels and fit classifier
        y_enc = self.label_encoder.fit_transform(y)
        self.classifier.fit(X_feat, y_enc)
        return self

    def predict(self, X):
        X_proc = self.text_preprocessor.transform(X)
        X_feat = self.feature_pipeline.transform(X_proc)
        preds = self.classifier.predict(X_feat)
        return self.label_encoder.inverse_transform(preds)

    def predict_proba(self, X):
        X_proc = self.text_preprocessor.transform(X)
        X_feat = self.feature_pipeline.transform(X_proc)
        return self.classifier.predict_proba(X_feat)

    def fit_predict(self, X, y=None):
        return self.fit(X, y).predict(X)


# === DATA LOADER ===
def load_dataset():
    dataset_dir = r"C:\my_library\homework1\task2dataset"
    train_path = os.path.join(dataset_dir, "train.parquet")
    validation_path = os.path.join(dataset_dir, "validation.parquet")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train dataset not found: {train_path}")
    if not os.path.exists(validation_path):
        raise FileNotFoundError(f"Validation dataset not found: {validation_path}")

    train_df = pd.read_parquet(train_path)
    valid_df = pd.read_parquet(validation_path)
    return train_df, valid_df


# === SAVE WITH COMPRESSION ===
def save_model_with_compression(model_package, filepath, size_threshold_mb=25):
    temp_path = filepath + '.temp'
    with open(temp_path, 'wb') as f:
        pickle.dump(model_package, f)
    size_mb = os.path.getsize(temp_path) / (1024 * 1024)
    if size_mb > size_threshold_mb:
        compressed = filepath + '.gz'
        with open(temp_path, 'rb') as fin, gzip.open(compressed, 'wb') as fout:
            fout.write(fin.read())
        os.remove(temp_path)
        if os.path.exists(filepath):
            os.remove(filepath)
        print(f"Model compressed: {size_mb:.2f}MB")
    else:
        if os.path.exists(filepath):
            os.remove(filepath)
        os.rename(temp_path, filepath)
        print(f"Model saved: {size_mb:.2f}MB")


# === MAIN FUNCTION ===
def main():
    try:
        train_df, valid_df = load_dataset()

        print(train_df['Gender'].value_counts(normalize=True))

        # Drop rows with missing essential values
        train_df = train_df.dropna(subset=['Name', 'Gender'])

        # Prepare training data
        X_train = train_df[['Name', 'Count', 'Probability']]
        y_train = train_df['Gender']

        # Train pipeline
        pipeline = CompletePipeline()
        pipeline.fit(X_train, y_train)

        # Full validation evaluation
        valid_df = valid_df.dropna(subset=['Name', 'Gender'])
        if not valid_df.empty:
            X_valid = valid_df[['Name', 'Count', 'Probability']]
            y_valid = valid_df['Gender']
            preds = pipeline.predict(X_valid)
            acc = accuracy_score(y_valid, preds)
            print(f"Validation Accuracy: {acc:.4f}")

        # Prepare model package
        model_package = {
            'pipeline': pipeline,
            'model_type': 'MLAbLogisticRegression',
            'classes': list(pipeline.label_encoder.classes_),
            'feature_names': ['Name', 'Count', 'Probability']
        }

        save_path = os.path.join(current_dir, "task2.pkl")
        save_model_with_compression(model_package, save_path)

        print("Gender prediction model for Task 2 ready.")

    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
