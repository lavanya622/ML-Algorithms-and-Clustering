# Machine Learning Pipeline

## Overview

This project demonstrates how to build a complete Machine Learning workflow using **Pipeline** and **ColumnTransformer** in Scikit-learn.

The project uses the Titanic dataset to demonstrate how numerical and categorical features can be processed differently and combined with a Machine Learning model in a single reusable workflow.

## Objective

The main objective of this project is to understand how Machine Learning pipelines simplify preprocessing and model training.

The project demonstrates:

* Handling missing values
* Numerical feature scaling
* Categorical feature encoding
* Using ColumnTransformer
* Building an end-to-end Machine Learning Pipeline
* Training a classification model
* Evaluating model performance

## Dataset

The project uses the **Titanic dataset**.

### Features Used

* `Pclass`
* `Sex`
* `Age`
* `SibSp`
* `Parch`
* `Fare`
* `Embarked`

### Target

* `Survived`

Target values:

* `0` – Did not survive
* `1` – Survived

The dataset contains both numerical and categorical features, along with missing values, making it suitable for demonstrating preprocessing pipelines.

## Technologies Used

* Python
* Pandas
* Matplotlib
* Scikit-learn

## Machine Learning Model

**Random Forest Classifier**

The model is integrated directly into the Machine Learning Pipeline after preprocessing.

## Project Workflow

```text
Dataset
   ↓
Data Inspection
   ↓
Feature Selection
   ↓
Train-Test Split
   ↓
Numerical Preprocessing
   ├── Missing Value Imputation
   └── Standard Scaling
   ↓
Categorical Preprocessing
   ├── Missing Value Imputation
   └── One-Hot Encoding
   ↓
ColumnTransformer
   ↓
Random Forest Classifier
   ↓
Prediction
   ↓
Model Evaluation
```

## Numerical Preprocessing

The numerical features are processed using a separate Pipeline.

### Steps

1. Missing values are replaced using the median.
2. Features are standardized using `StandardScaler`.

## Categorical Preprocessing

The categorical features are processed using another Pipeline.

### Steps

1. Missing values are replaced using the most frequent value.
2. Categorical values are converted into numerical form using `OneHotEncoder`.

## ColumnTransformer

`ColumnTransformer` is used to apply different preprocessing techniques to numerical and categorical features.

This allows both preprocessing workflows to be combined before passing the processed data to the Machine Learning model.

## Machine Learning Pipeline

The complete workflow combines:

* Preprocessing
* Feature transformation
* Random Forest classification

into a single Scikit-learn Pipeline.

This allows the complete workflow to be trained using a single `fit()` operation and used for prediction using `predict()`.

## Model Evaluation

The trained model is evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

A confusion matrix visualization is also generated using Matplotlib.

## Key Concepts Learned

* Machine Learning Pipeline
* ColumnTransformer
* SimpleImputer
* StandardScaler
* OneHotEncoder
* Numerical preprocessing
* Categorical preprocessing
* Train-Test Split
* Random Forest Classification
* Model Evaluation
* Reusable ML workflows

## Why Use a Pipeline?

Using a Pipeline helps keep preprocessing and model training organized in one workflow.

It also ensures that the same preprocessing process is consistently applied during training and prediction.

## Project Structure

```text
ml-pipeline/
│
├── data/
│   └── titanic.csv
│
└── pipeline.py
```

## Conclusion

This project provides practical experience in creating an end-to-end Machine Learning Pipeline using Scikit-learn.

It demonstrates how preprocessing, feature transformation, and model training can be combined into a clean and reusable workflow using **Pipeline and ColumnTransformer**.
