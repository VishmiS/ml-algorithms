import numpy as np
import math
from collections import Counter


def calculate_entropy(target_column):
    """Calculates the entropy of a target column."""
    elements, counts = np.unique(target_column, return_counts=True)
    entropy = 0
    total_items = len(target_column)
    if total_items == 0:
        return 0 # Entropy of an empty set is 0
    for i in range(len(elements)):
        proportion = counts[i] / total_items
        if proportion > 0: # Avoid log2(0)
            entropy -= proportion * math.log2(proportion)
    return entropy


def calculate_information_gain(data, split_attribute_name, target_name):
    """Calculates the information gain of a specific attribute."""
    # Calculate total entropy of the current dataset
    total_entropy = calculate_entropy(data[target_name])

    # Calculate weighted entropy after splitting on the attribute
    attribute_values, value_counts = np.unique(data[split_attribute_name], return_counts=True)
    weighted_entropy = 0
    total_items = len(data)

    for i in range(len(attribute_values)):
        value = attribute_values[i]
        subset_data = data[data[split_attribute_name] == value]
        subset_entropy = calculate_entropy(subset_data[target_name])
        proportion = value_counts[i] / total_items
        weighted_entropy += proportion * subset_entropy

    # Information Gain is the difference
    information_gain = total_entropy - weighted_entropy
    return information_gain


def find_best_split_attribute(data, features, target_name):
    """Finds the feature that provides the highest information gain."""
    best_feature = None
    max_ig = -1

    for feature in features:
        current_ig = calculate_information_gain(data, feature, target_name)
        if current_ig > max_ig:
            max_ig = current_ig
            best_feature = feature
    return best_feature


def id3_build_tree(data, original_data, features, target_name, parent_node_class=None, max_depth=None, current_depth=0):
    """Recursively builds the decision tree using ID3 principles."""

    # Base Cases:
    # 1. If all target values are the same, return that value as a leaf node.
    if len(np.unique(data[target_name])) <= 1:
        return np.unique(data[target_name])[0]

    # 2. If data is empty, return the majority class of the original full dataset (or parent's majority).
    elif len(data) == 0:
        return np.unique(original_data[target_name])[np.argmax(np.unique(original_data[target_name], return_counts=True)[1])]

    # 3. If no features left to split on, return the majority class of the current node.
    elif len(features) == 0:
        return parent_node_class

    # 4. If max_depth is specified and reached, return majority class of current node.
    elif max_depth is not None and current_depth >= max_depth:
        class_counts = Counter(data[target_name])
        return class_counts.most_common(1)[0][0]

    # Recursive Step:
    else:
        # Determine parent node class for use in deeper recursion if data becomes empty
        parent_node_class = Counter(data[target_name]).most_common(1)[0][0]

        # Find the best attribute to split on
        best_split_feature = find_best_split_attribute(data, features, target_name)

        # If no attribute provides positive information gain (e.g., all IGs are 0 or negative), make it a leaf.
        # This can happen if attributes don't help distinguish classes further.
        if best_split_feature is None or calculate_information_gain(data, best_split_feature, target_name) <= 0.001: # Add a small threshold for IG
            return parent_node_class

        # Create the tree structure as a dictionary
        tree = {best_split_feature: {}}

        # Remove the chosen attribute from the list of features for future splits
        remaining_features = [f for f in features if f != best_split_feature]

        # Grow the tree for each value of the best split feature
        for value in np.unique(data[best_split_feature]):
            subset_data = data[data[best_split_feature] == value]
            subtree = id3_build_tree(subset_data, data, remaining_features, target_name, parent_node_class, max_depth, current_depth + 1)
            tree[best_split_feature][value] = subtree

        return tree
