# f2b8e4d1-3c9a-4f7b-8e5d-2a6c9f8b4e7a
# !/usr/bin/env python3
# Description: This script implements a clustering pipeline using KMeans on textual symptom and treatment data.
# It includes feature extraction via TF-IDF, clustering, and model saving with optional compression.

import re
import string
import os
import sys
import gzip
import pickle
import numpy as np
import pandas as pd
from mlab.base import BaseEstimator
from mlab.clustering._kmeans import KMeans
from sentence_transformers import SentenceTransformer
from sklearn.metrics import silhouette_score, davies_bouldin_score


# Ensure mlab is in the import path
current_dir = os.path.dirname(__file__)
mlab_path = os.path.join(current_dir, 'mlab')
if mlab_path not in sys.path:
    sys.path.insert(0, mlab_path)


def save_model_with_compression(model_package, filepath, size_threshold_mb=25):
    temp_path = filepath + '.temp'
    with open(temp_path, 'wb') as f:
        pickle.dump(model_package, f)

    size_mb = os.path.getsize(temp_path) / (1024 * 1024)
    if size_mb > size_threshold_mb:
        comp_path = filepath + '.gz'
        with open(temp_path, 'rb') as fin, gzip.open(comp_path, 'wb') as fout:
            fout.write(fin.read())
        os.remove(temp_path)
        if os.path.exists(filepath):
            os.remove(filepath)
        print(f"Model compressed to: {size_mb:.2f} MB → {os.path.basename(comp_path)}")
    else:
        if os.path.exists(filepath):
            os.remove(filepath)
        os.rename(temp_path, filepath)
        print(f"Model saved normally: {size_mb:.2f} MB")


def find_best_cluster_count(X, cluster_range=range(5, 16), metric='silhouette'):
    results = []
    for k in cluster_range:
        print(f"Evaluating {k} clusters...")
        model = MLAbAlgorithmWrapper(n_clusters=k, random_state=42)
        model.fit(X)
        labels = model.predict(X)

        if metric == 'silhouette':
            score = silhouette_score(X, labels)
        elif metric == 'davies-bouldin':
            score = davies_bouldin_score(X, labels)
        else:
            raise ValueError("Unsupported metric. Choose 'silhouette' or 'davies-bouldin'.")

        results.append((k, score))
        print(f"Clusters: {k} | {metric.capitalize()} Score: {score:.4f}")

    return results



class TextPreprocessor(BaseEstimator):
    def __init__(self):
        import nltk
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        from nltk.corpus import stopwords
        self.STOPWORDS = set(stopwords.words('english'))
        self.PUNCTUATION_TABLE = str.maketrans('', '', string.punctuation)

    def clean_text(self, text):
        text = str(text).lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def remove_stopwords(self, text):
        from nltk.tokenize import word_tokenize
        tokens = word_tokenize(text)
        filtered = [w for w in tokens if w not in self.STOPWORDS]
        return ' '.join(filtered)

    def preprocess_column(self, col):
        return col.fillna('').map(self.clean_text).map(self.remove_stopwords)

    def transform(self, X):
        # Expect X DataFrame with 'Symptoms' and 'Treatments'
        X = X.copy()
        X['Symptoms'] = self.preprocess_column(X['Symptoms'])
        X['Treatments'] = self.preprocess_column(X['Treatments'])
        return X

    def fit(self, X, y=None):
        return self


class MedicalFeatureExtractor(BaseEstimator):
    def __init__(self):
        self.symptom_systems = {
            'cardiovascular': ['heart', 'cardiac', 'blood pressure', 'chest pain'],
            'respiratory': ['breathing', 'lung', 'cough', 'asthma'],
            'neurological': ['brain', 'nerve', 'headache', 'seizure'],
            'gastrointestinal': ['stomach', 'nausea', 'vomiting', 'diarrhea'],
            # Add more if needed
        }

        self.treatment_modalities = {
            'pharmacological': ['drug', 'medication', 'pill', 'antibiotic'],
            'surgical': ['surgery', 'operation', 'incision', 'procedure'],
            'therapeutic': ['therapy', 'physiotherapy', 'rehab'],
            'lifestyle': ['diet', 'exercise', 'sleep', 'routine'],
        }

        self.severity_keywords = {
            'mild': ['minor', 'slight', 'mild'],
            'moderate': ['moderate', 'ongoing'],
            'severe': ['severe', 'extreme', 'intense'],
            'emergency': ['emergency', 'urgent', 'life-threatening'],
        }

    def _match_categories(self, text, category_dict):
        text = text.lower()
        scores = {}
        for category, keywords in category_dict.items():
            scores[category] = sum(1 for kw in keywords if kw in text)
        return list(scores.values())

    def transform(self, X):
        X = X.copy()
        symptoms = X['Symptoms'].fillna('').astype(str)
        treatments = X['Treatments'].fillna('').astype(str)

        system_features = [self._match_categories(text, self.symptom_systems) for text in symptoms]
        severity_features = [self._match_categories(text, self.severity_keywords) for text in symptoms]
        modality_features = [self._match_categories(text, self.treatment_modalities) for text in treatments]

        return np.hstack([
            np.array(system_features),
            np.array(severity_features),
            np.array(modality_features)
        ])

    def fit(self, X, y=None):
        return self

class FeatureExtractor(BaseEstimator):
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.medical_feature_extractor = MedicalFeatureExtractor()

    def _combine(self, X):
        return (X["Symptoms"].fillna('') + ' [SEP] ' + X["Treatments"].fillna('')).tolist()

    def fit(self, X, y=None):
        # No fitting needed for sentence embeddings
        return self

    def transform(self, X):
        texts = self._combine(X)
        embeddings = self.model.encode(texts, show_progress_bar=True)
        medical_features = self.medical_feature_extractor.transform(X)
        return np.hstack([embeddings, medical_features])

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)


class MLAbAlgorithmWrapper(BaseEstimator):
    def __init__(self, n_clusters=5, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.algorithm = None

    def fit(self, X, y=None):
        # Convert to NumPy array if it's a DataFrame
        if isinstance(X, pd.DataFrame):
            X = X.values
        elif not isinstance(X, np.ndarray):
            X = np.array(X)

        self.algorithm = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
        self.algorithm.fit(X)
        return self

    def predict(self, X):
        if self.algorithm is None:
            raise ValueError("Must fit before calling predict()")

        if isinstance(X, pd.DataFrame):
            X = X.values
        elif not isinstance(X, np.ndarray):
            X = np.array(X)

        return self.algorithm.predict(X)


class CompletePipeline(BaseEstimator):
    def __init__(self, n_clusters=5, random_state=42):
        self.preprocessor = TextPreprocessor()
        self.feature_extractor = FeatureExtractor()
        self.algorithm_model = MLAbAlgorithmWrapper(n_clusters=n_clusters, random_state=random_state)
        self.last_features = None

    def fit(self, X, y=None):
        # X is raw dataframe with Symptoms and Treatments columns
        X_processed = self.preprocessor.transform(X)
        Xf = self.feature_extractor.fit_transform(X_processed)
        self.last_features = Xf
        self.algorithm_model.fit(Xf)  # fit clustering on features
        return self

    def predict(self, X):
        # X is raw dataframe again, pipeline cleans and transforms
        X_processed = self.preprocessor.transform(X)
        Xf = self.feature_extractor.transform(X_processed)
        return self.algorithm_model.predict(Xf)


def load_dataset():
    dataset_dir = r"C:\my_library\homework1\task1dataset"
    train_path = os.path.join(dataset_dir, "train.parquet")
    validation_path = os.path.join(dataset_dir, "validation.parquet")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train dataset not found: {train_path}")
    if not os.path.exists(validation_path):
        raise FileNotFoundError(f"Validation dataset not found: {validation_path}")

    train_df = pd.read_parquet(train_path)
    valid_df = pd.read_parquet(validation_path)
    return train_df, valid_df


def main():
    try:
        # Load data
        train_df, validation_df = load_dataset()
        print("Train shape:", train_df.shape)
        print("Validation shape:", validation_df.shape)

        # Train model
        feature_extractor = FeatureExtractor()
        Xf = feature_extractor.fit_transform(train_df)

        # Find best number of clusters using silhouette score
        scores = find_best_cluster_count(Xf, cluster_range=range(5, 16), metric='silhouette')
        best_k, best_score = max(scores, key=lambda x: x[1])
        print(f"\nBest number of clusters: {best_k} with score {best_score:.4f}")

        # Train final pipeline
        pipeline = CompletePipeline(n_clusters=best_k, random_state=42)
        pipeline.fit(train_df)

        # Predict clusters on training data for detailed categorical insights
        train_clusters = pipeline.predict(train_df)
        train_df['cluster'] = train_clusters

        print("\nDetailed Cluster Analysis on Training Data:")
        for cluster_id in range(best_k):
            cluster_subset = train_df[train_df['cluster'] == cluster_id]
            print(f"\nCluster {cluster_id} (n={len(cluster_subset)} samples):")

            # Top conditions/diseases in this cluster
            top_conditions = cluster_subset['Name'].value_counts().head(10)
            print("Top Conditions:")
            for cond, count in top_conditions.items():
                print(f"  - {cond}: {count} cases")

            # summarize categorical features if available, e.g., 'Category' or 'Specialty'
            if 'Category' in cluster_subset.columns:
                top_categories = cluster_subset['Category'].value_counts().head(5)
                print("Top Categories:")
                for cat, count in top_categories.items():
                    print(f"  - {cat}: {count} cases")

            # Sample Symptoms and Treatments for qualitative insights
            print("Sample Symptoms and Treatments:")
            for _, row in cluster_subset.sample(min(3, len(cluster_subset))).iterrows():
                print(f"  - Name: {row['Name']}")
                print(f"    Symptoms: {row['Symptoms'][:100]}{'...' if len(row['Symptoms']) > 100 else ''}")
                print(f"    Treatments: {row['Treatments'][:100]}{'...' if len(row['Treatments']) > 100 else ''}\n")

        # Predict clusters on validation data
        validation_df['cluster'] = pipeline.predict(validation_df)

        # Print cluster distribution and preview on validation data as before
        print(f"\nModel requested {pipeline.algorithm_model.n_clusters} clusters.")
        unique_clusters_val = validation_df['cluster'].nunique()
        print(f"Validation data assigned to {unique_clusters_val} unique clusters.")
        print("Cluster distribution (Validation):")
        print(validation_df['cluster'].value_counts())

        print("\nCluster distribution in Training Data:")
        print(train_df['cluster'].value_counts().sort_index())
        # Save model
        model_package = {
            'pipeline': pipeline,
            'model_type': 'KMeans',
            'feature_extractor': pipeline.feature_extractor
        }

        save_path = os.path.join(os.getcwd(), "task1.pkl")
        save_model_with_compression(model_package, save_path)

        print("Medical clustering model for Task 1 ready.")

        # plot_scores(scores, metric='silhouette')

    except Exception as e:
        print(f"Error during Task 1 execution: {e}")
        raise


if __name__ == "__main__":
    main()
