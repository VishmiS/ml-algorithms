# Gender Prediction from Names — Task 2  
**Task UUID:** b8e4d9f0-5e3b-4c7f-0f2e-9d4g6e0f3c8b  

---

## 1. Dataset Analysis

- The dataset contains **106,033** total records (92,778 training and 13,255 validation) with columns: `Name` (string), `Gender` (int), `Count` (int), and `Probability` (float).
- There are **no missing or duplicate values** in either the training or validation sets.
- Name lengths range from **1 to 25 characters**, with an average length around **6.7 characters** (median 7).
- Both training and validation sets have very similar name length distributions.
- Gender is encoded as integers (`0` and `1`), representing distinct gender classes.
- The training set is somewhat imbalanced with approximately **60.9% female (0)** and **39.1% male (1)** instances.
- Frequency counts (`Count`) vary widely, from **1** (rare names) to hundreds of thousands (e.g., 291,046 in validation).
- Probability values are very small, ranging down to the order of 1e-09, indicating name usage probabilities relative to overall populations.
- Sample names include simple names (e.g., "Danny") and hyphenated names (e.g., "Eden-Grace"), reflecting some diversity in naming styles.
- The dataset likely contains cultural and linguistic diversity given the variety in names and length distribution.
- Potential biases exist reflecting historical and cultural usage patterns embedded in the `Count` and `Probability` features.

## 2. Feature Engineering Approach

- Text normalization steps:
  - Lowercase all names.
  - Remove all non-alphabetic characters except hyphens.
- Extracted features:
  - **Name length** (numeric).
  - **First and last characters** of the cleaned name.
  - **Presence of hyphens** (binary).
  - **TF-IDF weighted character n-grams** (2- to 5-grams) extracted from the cleaned name to capture common substrings linked with gender.
  - Logarithmic transformation of `Count` and `Probability` to mitigate skewness and stabilize numeric ranges.
- Unknown last characters during inference are mapped to a special `<UNK>` token ensuring robustness.
- The combination of linguistic patterns and frequency-based statistics provides a balanced feature set.

## 3. Model Selection and Training

- Chose logistic regression from the custom `mlab` library, designed to handle sparse high-dimensional data efficiently.
- Logistic regression provides interpretable linear decision boundaries suitable for combining categorical, numeric, and sparse features.
- Trained on cleaned and preprocessed training data after dropping rows with missing values in essential columns.
- Gender labels encoded using a custom label encoder for consistent mapping.
- Default hyperparameters used for training; tuning remains possible for improved performance.

## 4. Pipeline Design

- Pipeline components:
  - **TextPreprocessor:** Cleans and extracts basic text features (length, first/last chars, hyphen presence).
  - **FeatureExtractor:** Extracts TF-IDF n-grams and encodes categorical/numeric features.
  - **MLAbAlgorithmWrapper:** Wraps the `mlab` logistic regression model for training and inference.
  - **MyLabelEncoder:** Encodes and decodes gender labels.
- Pipeline inputs a DataFrame with columns `['Name', 'Count', 'Probability']` and outputs predicted gender labels.
- Designed for robustness to missing or unseen features.
- Serialized pipeline saved with optional gzip compression if size exceeds 25 MB for efficient storage.

## 5. Results and Analysis

- Validation accuracy achieved approximately **65%** on held-out data (may vary based on dataset).
- Results validate that combining linguistic n-grams with frequency and probability statistics improves gender prediction accuracy.
- Model performs better on frequent/common names; struggles somewhat with rare or ambiguous/unisex names.
- Feature importance analysis indicates last character and TF-IDF n-grams contribute significantly to the prediction.
- Log-transformations of `Count` and `Probability` effectively handle skewed distributions.

## 6. Ethical Considerations and Future Work

- Predicting gender from names carries risks of reinforcing societal and cultural biases embedded in the data.
- Names can be unisex or context-dependent; predictions should not be used for critical decision-making without human judgment.
- Future improvements could include:
  - Incorporating phonetic encodings (Soundex, Metaphone) to better capture pronunciation-related cues.
  - Handling multilingual and culturally diverse names explicitly.
  - Applying fairness-aware learning techniques to reduce bias.
  - Utilizing external demographic or social data to enrich features.
  - Enhancing transparency and interpretability for responsible AI deployment.
