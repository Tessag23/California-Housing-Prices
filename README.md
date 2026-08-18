# California Housing Price Prediction

This project aims to predict California housing prices using various machine learning techniques. It covers the entire data science pipeline from data loading and cleaning to feature engineering, model training, and evaluation.

## Project Overview
This project builds a regression model to predict median housing values in California districts based on various geographical and socioeconomic factors.

## Dataset
The dataset used is the California Housing Prices dataset, obtained from Kaggle Hub. It includes features such as `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, and `ocean_proximity`, with `median_house_value` as the target variable.

## Methodology

### Data Loading
The dataset is loaded using `kagglehub` and `pandas`.

### Data Quality and Cleaning
-   **Shape and Head:** Initial inspection of data dimensions and first few rows.
-   **Data Types:** Checked column data types using `df.info()` and `df.dtypes`.
-   **Descriptive Statistics:** Summarized numerical columns using `df.describe()` and categorical columns using `df.describe(include="object")`.
-   **Duplicate Rows:** Verified no duplicate rows exist.
-   **Missing Values:** Identified and handled missing values in `total_bedrooms` by filling them with the median value.
-   **Categorical Data Cleaning:** Cleaned `ocean_proximity` by removing leading/trailing spaces and converting to uppercase for consistency.
-   **Negative Values:** Checked for and confirmed no negative values in relevant numerical columns.
-   **Outlier Detection:** Box plots were used to visualize outliers in `total_rooms`, `population`, `total_bedrooms`, and `median_income`. Outliers were noted but not removed, as they might represent real housing situations.

### Feature Engineering
New features were created to provide more meaningful insights:
-   `rooms_per_household`= `total_rooms` / `households`
-   `bedrooms_per_room`= `total_bedrooms` / `total_rooms`
-   `population_per_household`= `population` / `households`

### Feature Transformation
-   **Log Transformation:** Applied `np.log1p` to `total_rooms`, `total_bedrooms`, `population`, and `households` to reduce skewness in their distributions.

### Data Splitting
The dataset was split into training and testing sets with an 80-20 ratio using `sklearn.model_selection.train_test_split`.

### Feature Scaling
-   **One-Hot Encoding:** The categorical `ocean_proximity` column was converted into numerical format using `OneHotEncoder` from `sklearn.preprocessing`. `handle_unknown="ignore"` and `sparse_output=False` were used, and care was taken to avoid data leakage by fitting only on the training data.
-   **Standardization:** Numerical columns were scaled using `StandardScaler` from `sklearn.preprocessing` to standardize their range. The scaler was `fit_transform` on the training data and only `transform` on the test data to prevent data leakage.

### Model Training
A `RandomForestRegressor` model was trained using the preprocessed training data.

### Model Evaluation
The model's performance was evaluated using:
-   Mean Absolute Error (MAE)
-   Mean Squared Error (MSE)
-   Root Mean Squared Error (RMSE)
-   R-squared (R²)

## Results
The Random Forest Regressor achieved the following metrics:
-   **MAE**: 32357.26
-   **MSE**: 2536401244.58
-   **RMSE**: 50362.70
-   **R²**: 0.8064

An actual vs. predicted values plot was generated to visually inspect the model's performance. The results indicate a reasonably good fit, with predictions generally following the actual values.

## Feature Importance
`median_income` was identified as the most important feature for predicting housing values, followed by `ocean_proximity_INLAND` and `population_per_household`.