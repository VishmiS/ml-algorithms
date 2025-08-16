import random
import numpy as np
import pandas as pd
from collections import Counter
from typing import Any, Optional
from mlab.base import BaseClassifier


class RandomForestClassifier(BaseClassifier):
    def __init__(self, n_estimators=100, max_depth=10, min_samples_split=2,
                 min_samples_leaf=1, min_information_gain=1e-4, max_features=None,
                 class_weights=None, bootstrap=True, feature_sampling_ratio=1.0,
                 correlation_threshold=0.95, early_stopping=True, patience=5,
                 random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_information_gain = min_information_gain
        self.max_features = max_features
        self.class_weights = class_weights or {}
        self.bootstrap = bootstrap
        self.feature_sampling_ratio = feature_sampling_ratio
        self.correlation_threshold = correlation_threshold
        self.early_stopping = early_stopping
        self.patience = patience
        self.random_state = random_state

        if random_state is not None:
            random.seed(random_state)
            np.random.seed(random_state)

        self.trees = []
        self.default_class = None
        self.feature_names = None
        self.feature_importances_ = Counter()

    def _get_random_features(self, all_features):
        total = len(all_features)
        if isinstance(self.max_features, int):
            k = self.max_features
        elif self.max_features == 'sqrt':
            k = int(np.sqrt(total))
        elif self.max_features == 'log2':
            k = int(np.log2(total)) + 1
        else:
            k = total
        return random.sample(all_features, k)

    def _remove_correlated_features(self, df):
        target_col = "__target__"
        feature_df = df.drop(columns=[target_col])
        corr_matrix = feature_df.corr(numeric_only=True).abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > self.correlation_threshold)]
        return df.drop(columns=to_drop)

    def _calculate_entropy(self, col):
        if len(col) == 0:
            return 0.0
        classes, counts = np.unique(col, return_counts=True)
        weights = np.array([self.class_weights.get(cls, 1.0) for cls in classes])
        weighted_counts = counts * weights
        probs = weighted_counts / weighted_counts.sum()
        return -np.sum(probs * np.log2(np.clip(probs, 1e-8, 1)))

    def _calculate_information_gain(self, data, feature, target):
        total_entropy = self._calculate_entropy(data[target])
        weighted_entropy = 0
        total_items = len(data[target])

        col = data[feature]
        mask = ~pd.isnull(col)
        subset = data[mask]
        if len(subset) == 0:
            return 0

        grouped = subset.groupby(col)
        for _, group in grouped:
            subset_entropy = self._calculate_entropy(group[target])
            weighted_entropy += (len(group) / total_items) * subset_entropy

        missing_count = total_items - len(subset)
        if missing_count > 0:
            missing_entropy = self._calculate_entropy(data.loc[~mask, target])
            weighted_entropy += (missing_count / total_items) * missing_entropy

        return total_entropy - weighted_entropy

    def _find_best_split(self, data, features, target):
        best_feature = None
        max_ig = -1
        for feature in features:
            ig = self._calculate_information_gain(data, feature, target)
            if ig > max_ig:
                max_ig = ig
                best_feature = feature
        if best_feature is not None:
            self.feature_importances_[best_feature] += max_ig
        return best_feature, max_ig

    def _build_tree(self, data, features, target, parent_node_class=None, current_depth=0):
        if len(data) == 0:
            return parent_node_class or self.default_class
        if len(np.unique(data[target])) == 1:
            return np.unique(data[target])[0]
        if len(features) == 0 or (self.max_depth is not None and current_depth >= self.max_depth):
            return Counter(data[target]).most_common(1)[0][0]
        if len(data) < self.min_samples_leaf:
            return Counter(data[target]).most_common(1)[0][0]

        parent_node_class = Counter(data[target]).most_common(1)[0][0]

        if 0 < self.feature_sampling_ratio < 1.0:
            k = max(1, int(len(features) * self.feature_sampling_ratio))
            sampled_features = random.sample(features, k)
        else:
            sampled_features = features

        best_feature, best_ig = self._find_best_split(data, sampled_features, target)
        if best_feature is None or best_ig < self.min_information_gain:
            return parent_node_class

        tree = {best_feature: {}}
        for value, subset in data.groupby(best_feature, dropna=False):
            subtree = self._build_tree(
                subset, [f for f in features if f != best_feature], target,
                parent_node_class, current_depth + 1
            )
            tree[best_feature][value] = subtree
        return tree

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> Any:
        self.feature_names = [f"f{i}" for i in range(X.shape[1])]
        df = pd.DataFrame(X, columns=self.feature_names)
        df["__target__"] = y.ravel()

        # Compute class weights if not provided
        if not self.class_weights:
            class_counts = Counter(df["__target__"])
            total = sum(class_counts.values())
            num_classes = len(class_counts)
            self.class_weights = {
                cls: total / (num_classes * count)
                for cls, count in class_counts.items()
            }

        if len(df) > len(np.unique(df["__target__"])):
            df = self._remove_correlated_features(df)
        self.feature_names = df.drop(columns="__target__").columns.tolist()
        self.default_class = Counter(df["__target__"]).most_common(1)[0][0]
        self.trees = []

        best_val_acc = 0
        no_improve_rounds = 0

        for i in range(self.n_estimators):
            sample = self._stratified_bootstrap(df, n_samples=len(df), replace=self.bootstrap)
            tree = self._build_tree(sample, self.feature_names, "__target__")
            self.trees.append(tree)

            # Early stopping
            if self.early_stopping and X_val is not None and y_val is not None:
                val_pred = self.predict(X_val)
                acc = (val_pred.ravel() == y_val.ravel()).mean()
                if acc > best_val_acc:
                    best_val_acc = acc
                    no_improve_rounds = 0
                else:
                    no_improve_rounds += 1
                    if no_improve_rounds >= self.patience:
                        break

    def _predict_instance(self, instance: dict, tree):
        while isinstance(tree, dict):
            feature = next(iter(tree))
            value = instance.get(feature, None)
            branch = tree[feature]
            if value in branch:
                tree = branch[value]
            elif pd.isna(value) and np.nan in branch:
                tree = branch[np.nan]
            else:
                leaf_vals = [v for v in branch.values() if not isinstance(v, dict)]
                return Counter(leaf_vals).most_common(1)[0][0] if leaf_vals else self.default_class
        return tree

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        X = X.reindex(columns=self.feature_names, fill_value=np.nan)

        predictions = []
        for i in range(len(X)):
            instance = X.iloc[i].to_dict()
            tree_preds = [self._predict_instance(instance, tree) for tree in self.trees]
            final_pred = Counter(tree_preds).most_common(1)[0][0]
            predictions.append(final_pred)
        return np.array(predictions).reshape(-1, 1)

    def _stratified_bootstrap(self, df, n_samples=None, replace=True):
        target_col = "__target__"
        if n_samples is None:
            n_samples = len(df)

        class_counts = df[target_col].value_counts(normalize=True)
        samples = []
        for cls, proportion in class_counts.items():
            cls_data = df[df[target_col] == cls]
            sample_size = max(1, int(n_samples * proportion))
            chosen = cls_data.sample(n=sample_size, replace=replace, random_state=self.random_state)
            samples.append(chosen)

        return pd.concat(samples).sample(frac=1, random_state=self.random_state).reset_index(drop=True)