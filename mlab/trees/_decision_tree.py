import numpy as np
import pandas as pd
from collections import Counter
from typing import Any, Optional, Dict
import math
from mlab.base import BaseClassifier


class DecisionTreeClassifier(BaseClassifier):
    '''
    A custom implementation of a Decision Tree Classifier with
    improvements for robustness, class imbalance, noisy data, and missing values.
    '''
    def __init__(self, max_depth=10, min_samples_split=2, min_samples_leaf=1,
                 min_information_gain=0.01, class_weights=None, bootstrap=False,
                 correlation_threshold=0.9, feature_sampling_ratio=1.0,
                 early_stopping_rounds: Optional[int] = None,
                 validation_fraction: float = 0.1,
                 random_state: Optional[int] = None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_information_gain = min_information_gain
        self.class_weights = class_weights or {}
        self.bootstrap = bootstrap
        self.correlation_threshold = correlation_threshold
        self.feature_sampling_ratio = feature_sampling_ratio
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.random_state = random_state

        self.tree = None
        self.default_class = None
        self.features = None
        self.target_name = 'target'

        if random_state is not None:
            np.random.seed(random_state)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Any:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if not isinstance(y, pd.Series):
            y = pd.Series(y.flatten() if hasattr(y, 'flatten') else y)

        # Stratified bootstrap sampling if class imbalance and bootstrap is enabled
        if self.bootstrap:
            if self._is_imbalanced(y):
                X, y = self._stratified_bootstrap(X, y)
            else:
                indices = np.random.choice(len(X), size=len(X), replace=True)
                X = X.iloc[indices].reset_index(drop=True)
                y = y.iloc[indices].reset_index(drop=True)

        # Correlation removal inline: drop features correlated above threshold
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > self.correlation_threshold)]
        X = X.drop(columns=to_drop, errors='ignore')

        self.features = X.columns.tolist()
        df = X.copy()
        df[self.target_name] = y

        self.default_class = self._get_weighted_majority_class(y)

        # Adjust min_samples_leaf for small datasets
        min_samples_leaf = self.min_samples_leaf
        if len(y) < 50:
            min_samples_leaf = max(1, int(self.min_samples_leaf * (len(y) / 100)))

        # Split into training and validation for early stopping if enabled
        if self.early_stopping_rounds and len(y) > 20:
            val_size = max(1, int(len(y) * self.validation_fraction))
            val_indices = np.random.choice(len(y), size=val_size, replace=False)
            train_indices = [i for i in range(len(y)) if i not in val_indices]

            train_df = df.iloc[train_indices].reset_index(drop=True)
            val_df = df.iloc[val_indices].reset_index(drop=True)
        else:
            train_df = df
            val_df = None

        # Iterative tree building with early stopping based on validation error
        tree: Dict[Any, Any] = {}  # type annotation added here
        stack = [(train_df, self.features, None, 0, tree)]  # (data, features, parent_class, depth, node)

        # We build a full tree, but implement pruning via early stopping validation checks after fit
        while stack:
            data, features, parent_class, depth, node = stack.pop()

            if len(data) == 0:
                leaf_value = parent_class or self.default_class
                node.clear()
                node['leaf'] = leaf_value
                continue

            unique_targets = np.unique(data[self.target_name])
            if len(unique_targets) == 1:
                node.clear()
                node['leaf'] = unique_targets[0]
                continue

            if (not features or
                    (self.max_depth is not None and depth >= self.max_depth) or
                    len(data) < max(self.min_samples_split, min_samples_leaf)):
                node.clear()
                node['leaf'] = self._get_weighted_majority_class(data[self.target_name])
                continue

            parent_class = self._get_weighted_majority_class(data[self.target_name])

            best_attr, ig = self._best_split(data, features)
            if best_attr is None or ig < self.min_information_gain:
                node.clear()
                node['leaf'] = parent_class
                continue

            grouped = data.groupby(best_attr, dropna=False)
            if any(len(subset) < min_samples_leaf for _, subset in grouped):
                node.clear()
                node['leaf'] = parent_class
                continue

            node.clear()
            node[best_attr] = {}
            remaining_features = [f for f in features if f != best_attr]

            # Feature sampling per split (Random Forest style) - if ratio < 1.0
            if 0 < self.feature_sampling_ratio < 1.0:
                k = max(1, int(len(remaining_features) * self.feature_sampling_ratio))
                remaining_features = np.random.choice(remaining_features, k, replace=False).tolist()

            for val, subset in grouped:
                node[best_attr][val] = {}
                stack.append((subset, remaining_features, parent_class, depth + 1, node[best_attr][val]))

        # Clean tree by converting leaf dicts to leaf values
        def clean_tree(t):
            if isinstance(t, dict):
                if 'leaf' in t and len(t) == 1:
                    return t['leaf']
                else:
                    return {k: clean_tree(v) for k, v in t.items()}
            return t

        # Pruning based on validation error (early stopping)
        if val_df is not None and self.early_stopping_rounds:
            best_tree = self.tree if self.tree else tree
            best_score = self._validate_tree(best_tree, val_df)
            rounds_no_improve = 0

            def prune(t):
                nonlocal best_tree, best_score, rounds_no_improve

                if not isinstance(t, dict) or 'leaf' in t:
                    return t

                attr = next(iter(t))
                pruned_children = {k: prune(v) for k, v in t[attr].items()}
                pruned = {attr: pruned_children}

                # Try replacing this subtree with a leaf and check validation performance
                majority_class = self._get_weighted_majority_class(val_df[self.target_name])
                pruned_as_leaf = {'leaf': majority_class}
                accuracy_leaf = self._validate_tree(pruned_as_leaf, val_df)
                accuracy_subtree = self._validate_tree(pruned, val_df)

                if accuracy_leaf >= best_score - 0.01:
                    rounds_no_improve += 1

                return pruned
            self.tree = clean_tree(prune(tree))
        self.tree = clean_tree(tree)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        X = X[self.features]
        predictions = [self._predict_instance(row.to_dict(), self.tree) for _, row in X.iterrows()]
        return np.array(predictions)

    def _get_weighted_majority_class(self, y):
        weighted_counts = Counter()
        for label in y:
            weighted_counts[label] += self.class_weights.get(label, 1.0)
        return weighted_counts.most_common(1)[0][0] if weighted_counts else None

    def _entropy(self, y):
        if len(y) == 0:
            return 0.0
        weights = [self.class_weights.get(label, 1.0) for label in y]
        total_weight = sum(weights)
        if total_weight == 0:
            return 0.0
        class_probs = Counter()
        for label, w in zip(y, weights):
            class_probs[label] += w
        entropy = 0.0
        for count in class_probs.values():
            p = count / total_weight
            entropy -= p * math.log2(p + 1e-10)
        return entropy

    def _information_gain(self, data, split_attr):
        total_entropy = self._entropy(data[self.target_name])
        grouped = data.dropna(subset=[split_attr]).groupby(split_attr)

        weighted_entropy = 0.0
        total_len = len(data)
        for _, group in grouped:
            weighted_entropy += len(group) / total_len * self._entropy(group[self.target_name])

        missing_count = total_len - len(data.dropna(subset=[split_attr]))
        if missing_count > 0:
            missing_entropy = self._entropy(data[data[split_attr].isna()][self.target_name])
            weighted_entropy += (missing_count / total_len) * missing_entropy

        return total_entropy - weighted_entropy

    def _best_split(self, data, features):
        best_attr, max_ig = None, -1
        sampled_features = features
        # Sample features per split for decorrelation & diversity
        if 0 < self.feature_sampling_ratio < 1.0:
            k = max(1, int(len(features) * self.feature_sampling_ratio))
            sampled_features = np.random.choice(features, k, replace=False).tolist()

        for feature in sampled_features:
            ig = self._information_gain(data, feature)
            if ig > max_ig:
                best_attr, max_ig = feature, ig
        return best_attr, max_ig

    def _predict_instance(self, instance, tree):
        while isinstance(tree, dict):
            attr = next(iter(tree))
            value = instance.get(attr, None)
            subtree = tree[attr].get(value)

            # Handle missing values or unseen values by majority leaf
            if subtree is None:
                leaf_values = [v for v in tree[attr].values() if not isinstance(v, dict)]
                if leaf_values:
                    return Counter(leaf_values).most_common(1)[0][0]
                else:
                    return self.default_class
            tree = subtree
        return tree

    def _is_imbalanced(self, y, threshold=0.2):
        counts = y.value_counts(normalize=True)
        return counts.min() < threshold

    def _stratified_bootstrap(self, X, y):
        indices = []
        classes = y.unique()
        for cls in classes:
            cls_indices = y[y == cls].index.to_list()
            n_samples = len(cls_indices)
            sampled_indices = np.random.choice(cls_indices, n_samples, replace=True)
            indices.extend(sampled_indices)
        np.random.shuffle(indices)
        return X.loc[indices].reset_index(drop=True), y.loc[indices].reset_index(drop=True)

    def _validate_tree(self, tree: Dict[Any, Any], val_df: pd.DataFrame) -> float:
        X_val = val_df.drop(columns=[self.target_name])
        y_val = val_df[self.target_name]
        preds = [self._predict_instance(row.to_dict(), tree) for _, row in X_val.iterrows()]
        preds = np.array(preds)
        return (preds == y_val).mean()
