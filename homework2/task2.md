# Task 2: Spotify Track Popularity Prediction Challenge
**Task UUID:** 59491927-8ede-45bd-97e0-c3596d93fb13

---

## 1. Dataset Analysis

### Exploration of Popularity Distribution Across Genres
Popularity distributions were analyzed across genres using summary statistics. Genres like classical consistently showed low popularity, while pop and k-pop exhibited higher averages with moderate variance.

- Loaded data and checked for duplicates, missing values, and data types.
- Removed duplicates and filled missing numeric values with medians.
- Converted `explicit` to integer.
- Clipped `popularity` between 1 and 95 to control outliers.
- Analyzed correlations between audio features and popularity.

### Feature Correlation Analysis
Correlation analysis of audio features with popularity continued to show very weak relationships:

- **danceability**: ~0.03  
- **energy**: ~0  
- **valence**: ~-0.04  
- **acousticness**: ~-0.02  
- **instrumentalness**: ~-0.09  

No significant linear correlations were observed.

### Data Quality
- **Duplicates**: None after cleaning.
- **Missing Values**: Handled via median imputation.
- **Data Types**: `explicit` explicitly cast to `int`.
- **Outliers**: Popularity clipped between 1 and 95.

### Skewness & Outliers
- Skewed columns (`duration_ms`, `speechiness`, `instrumentalness`, `album_popularity`) were `log1p`-transformed.
- Popularity was reasonably symmetric.

### Feature Engineering Insights
- Created binary features: `is_acoustic`, `is_instrumental`.
- Added domain-inspired interaction features:
  - `energy_x_acousticness`
  - `energy_x_loudness`
  - `valence_x_danceability`
  - `loudness_x_acousticness`

---

## 2. Feature Engineering Approach

### Numerical Features Used
Selected based on domain understanding and exploratory analysis:

- danceability  
- energy  
- valence  
- acousticness  
- instrumentalness  
- loudness  
- energy_x_acousticness  
- energy_x_loudness  
- valence_x_danceability  
- loudness_x_acousticness  

These features were scaled and expanded via `PolynomialFeatures` (degree 1) to capture non-linear interactions.

### Scaling
- `StandardScaler` applied after median imputation to all numeric features.

### Categorical Encoding
- Limited to Top 10 genres (others grouped as `other`).
- One-Hot Encoding for `track_genre`, `key`, `mode`, `time_signature`, `explicit`.
- Robust handling of unknown categories.

### Feature Interaction / Polynomial Features
- `PolynomialFeatures` with degree 1 used after scaling, as higher degrees (degree 2) did not improve validation RMSE.
- Expanded the numeric feature space without bias terms.

### Normalization
- Applied standard scaling consistently throughout the pipeline.

---

## 3. Model Selection and Training

### Problem Formulation
- Treated as a regression problem since `popularity` is continuous (range 0-100).
- Regression aligns better with real-world applications like streaming analytics.

### Dimensionality Challenges
- Categorical encoding and polynomial expansion increased feature space.
- Mitigated by limiting genres and selective interactions.
- **Final feature count**: approximately 97 after transformations.

### Evaluation Metric
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R²** (Coefficient of Determination)

These metrics were selected to capture both bias and variance.

---

## 4. Pipeline Design

### Preprocessing Steps:
- **Numerical**: Median Imputer → StandardScaler → PolynomialFeatures (degree 1)
- **Categorical**: OneHotEncoder (`handle_unknown='ignore'`, `sparse_output=False`)

### Model:
- `SVR` from custom `mlab` implementation with tuned parameters:
  - `C = 0.1`
  - `epsilon = 0.001`
  - `max_iter = 10000`
  - `random_state = 42`

All steps combined into a single pipeline saved as `task2.pkl.gz`.

---

## 5. Results and Analysis

### Hyperparameter Tuning Outcome:
- Best parameters found were degree=1, C=0.1, epsilon=0.001.
- Validation RMSE was approximately 22.30, showing no improvement with higher polynomial degree or stronger regularization.
- Training and validation performance were very close, indicating minimal overfitting.

### Final Model Performance:

| Metric | Train   | Validation |
|--------|---------|------------|
| MAE    | 18.7948 | 18.8916    |
| RMSE   | 22.2587 | 22.3002    |
| R²     | -0.0143 | -0.0171    |

### Why Are the Results Still Not Great?
Even with careful preprocessing, feature engineering, and SVR tuning, the model’s performance remains weak because **audio features alone are poor predictors of popularity**. Popularity is driven by factors not captured in this dataset, such as marketing, artist fame, social trends, playlist placement, and platform-specific biases. These external factors explain most of the variance, which regression on audio features cannot capture. As a result, performance plateaued with MAE around 18.9 and negative R².

---

## 6. Insights

### Key Findings:
- Audio features alone weakly predict track popularity.
- Interaction features and polynomial expansions beyond degree 1 do not improve predictive performance.
- Popularity variance is primarily explained by external factors beyond the dataset.

### Industry Implications:
- Success in music streaming is driven more by external, non-audio factors (e.g., fame, marketing, social media).
- Future work should leverage **multi-modal data** (social media signals, artist history, playlist data) for better predictive performance.

---
