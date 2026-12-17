# 🌳 Decision Tree Classification

A practical Machine Learning project demonstrating **Decision Tree Classification** using two real-world style datasets. The project covers complete data preprocessing, model training, evaluation, visualization, feature importance, and handling of **imbalanced datasets** using oversampling and undersampling techniques.

---

## 📌 Project Overview

A **Decision Tree** is a supervised Machine Learning algorithm used for both classification and regression problems.

In this project, Decision Tree Classification was implemented on two different datasets:

1. **Student Performance Dataset** — Standard Decision Tree Classification
2. **Loan Approval Dataset** — Decision Tree Classification with Imbalanced Data Handling

The second dataset was additionally used to understand how class imbalance can affect classification and how sampling techniques can be applied to the training data.

---

## 🎯 Objectives

* Understand Decision Tree Classification practically
* Perform data preprocessing and preparation
* Train and evaluate a Decision Tree Classifier
* Understand Gini impurity and tree splitting
* Visualize the trained Decision Tree
* Analyze feature importance
* Identify class imbalance
* Apply oversampling and undersampling techniques
* Compare model behavior after balancing the training data

---

# 📊 Dataset 1 — Student Performance

### Dataset Features

| Feature                 | Description                          |
| ----------------------- | ------------------------------------ |
| `Student_ID`            | Unique student identifier            |
| `Study_Hours`           | Hours spent studying                 |
| `Attendance`            | Student attendance percentage        |
| `Previous_Marks`        | Previous academic marks              |
| `Assignments_Completed` | Number of completed assignments      |
| `Sleep_Hours`           | Average sleep hours                  |
| `Pass`                  | Target variable indicating pass/fail |

### Target

```text
Pass
```

The target is binary:

```text
0 → Fail
1 → Pass
```

### Model Used

The Student Performance dataset was used for a **standard Decision Tree Classification workflow**.

The `Student_ID` column was treated as an identifier rather than a predictive feature.

---

# 💳 Dataset 2 — Loan Approval

### Dataset Features

| Feature        | Description           |
| -------------- | --------------------- |
| `age`          | Applicant age         |
| `income`       | Applicant income      |
| `credit_score` | Credit score          |
| `city`         | Applicant city        |
| `gender`       | Applicant gender      |
| `purchases`    | Number of purchases   |
| `loan_amount`  | Requested loan amount |
| `approved`     | Loan approval target  |

### Target

```text
approved
```

Binary classification:

```text
0 → Not Approved
1 → Approved
```

This dataset was also used to study **imbalanced classification**.

---

# 🌳 Decision Tree Classifier

The Decision Tree model was implemented using `DecisionTreeClassifier` from Scikit-learn.

### Model Configuration

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(
    criterion='gini',
    splitter='best',
    random_state=42,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=2
)
```

### Parameter Explanation

| Parameter              | Purpose                                  |
| ---------------------- | ---------------------------------------- |
| `criterion='gini'`     | Uses Gini impurity to select splits      |
| `splitter='best'`      | Selects the best available split         |
| `random_state=42`      | Provides reproducible results            |
| `max_depth=5`          | Limits tree depth                        |
| `min_samples_split=10` | Minimum samples required to split a node |
| `min_samples_leaf=2`   | Minimum samples required in a leaf       |

These parameters help control the complexity of the Decision Tree and reduce unnecessary overfitting.

---

# 🔄 Machine Learning Workflow

The overall workflow followed in the project was:

```text
Dataset
   ↓
Data Inspection
   ↓
Data Cleaning
   ↓
Missing Value Handling
   ↓
Categorical Data Encoding
   ↓
Feature / Target Separation
   ↓
Train-Test Split
   ↓
Decision Tree Classifier
   ↓
Model Training
   ↓
Prediction
   ↓
Model Evaluation
   ↓
Tree Visualization
   ↓
Feature Importance
```

For the imbalanced dataset, an additional workflow was performed:

```text
Training Data
      ↓
Check Class Distribution
      ↓
 ┌───────────────┐
 │ Imbalance     │
 └───────────────┘
      ↓
 ┌─────────────────────────────┐
 │ Sampling Techniques         │
 ├─────────────────────────────┤
 │ Random Oversampling         │
 │ SMOTE                       │
 │ Random Undersampling        │
 └─────────────────────────────┘
      ↓
Decision Tree
      ↓
Evaluation
```

---

# ⚖️ Imbalanced Data Handling

The Loan Approval dataset was also used to understand **imbalanced classification**.

Before applying balancing techniques, the class distribution was checked to understand whether one target class had significantly more observations than the other.

```python
print(y.value_counts())
print(y.value_counts(normalize=True) * 100)
```

The balancing techniques were applied **only to the training data**, while the test set was kept untouched for evaluation.

---

## 📈 Oversampling Techniques

Oversampling increases the number of samples in the minority class.

### 1. Random Oversampling

Random Oversampling increases the minority class by randomly selecting existing minority samples with replacement.

Conceptually:

```text
Minority Class
      ↓
Randomly duplicate samples
      ↓
Balanced Training Data
```

---

### 2. SMOTE

**SMOTE (Synthetic Minority Over-sampling Technique)** generates synthetic minority-class samples instead of simply duplicating existing observations.

Conceptually:

```text
Minority Samples
      ↓
Find neighbouring samples
      ↓
Generate synthetic samples
      ↓
Balanced Training Data
```

SMOTE was applied to the training data before training the Decision Tree.

---

# 📉 Undersampling Technique

### Random Undersampling

Random Undersampling reduces the number of samples belonging to the majority class.

```text
Majority Class
      ↓
Randomly remove samples
      ↓
Balanced Training Data
```

This can make the classes more balanced while reducing the size of the training dataset.

---

# 🧪 Sampling Experiments

The imbalanced-data experiment followed this structure:

```text
Original Training Data
        │
        ├── Original Data
        │
        ├── Random Oversampling
        │
        ├── SMOTE
        │
        └── Random Undersampling
                │
                ↓
       Decision Tree Classifier
                │
                ↓
            Prediction
                │
                ↓
            Evaluation
```

The **same untouched test set** was used for evaluating the different approaches so that the model comparisons remained consistent.

---

# 📏 Model Evaluation

The Decision Tree models were evaluated using standard classification metrics.

### Accuracy

Measures the proportion of correctly classified observations.

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
```

### Confusion Matrix

Shows the number of:

* True Positives
* True Negatives
* False Positives
* False Negatives

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print(cm)
```

### Classification Report

The classification report provides:

* Precision
* Recall
* F1-score
* Support

```python
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))
```

For the imbalanced-data experiments, these metrics were considered to understand the effect of different sampling techniques on classification performance.

---

# 🌳 Decision Tree Visualization

The trained Decision Tree can be visualized to understand how the model makes decisions.

```python
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Fail', 'Pass'],
    filled=True
)

plt.show()
```

The visualization helps understand:

* Root node
* Decision splits
* Feature conditions
* Leaf nodes
* Class predictions

---

# ⭐ Feature Importance

Decision Trees provide feature importance values that indicate how useful each feature was for making predictions.

```python
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance)
```

This helps identify which features contributed more to the model's decision-making process.

---

# 🧠 Key Concepts Practiced

### Decision Tree

A tree-based supervised learning algorithm that makes predictions through a sequence of feature-based decisions.

### Gini Impurity

A measure used to determine how mixed the classes are within a node.

### Maximum Depth

Controls how deep the tree can grow.

### Minimum Samples Split

Defines the minimum number of samples required to split a node.

### Minimum Samples Leaf

Defines the minimum number of samples required in a leaf node.

### Class Imbalance

Occurs when one target class has considerably more observations than another.

### Oversampling

Increases minority-class observations.

Techniques used:

* Random Oversampling
* SMOTE

### Undersampling

Reduces majority-class observations.

Technique used:

* Random Undersampling

---

# 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Imbalanced-learn
* Jupyter Notebook / VS Code
* Git & GitHub

---

# 📂 Project Structure

```text
Decision-Tree/
│
├── data/
│   ├── student_performance.csv
│   └── loan_approval.csv
│
├── notebooks/
│   └── decision_tree.ipynb
│
├── README.md
```

> Update the filenames above according to the actual files in your repository.

---

# 🎓 Learning Outcomes

Through this practical implementation, I learned:

* How Decision Tree Classification works
* How Gini impurity is used for splitting
* How tree hyperparameters control model complexity
* How to evaluate classification models
* How to visualize a Decision Tree
* How to interpret feature importance
* How class imbalance affects classification
* How Random Oversampling works
* How SMOTE generates synthetic minority samples
* How Random Undersampling works
* Why resampling should be performed only on training data
* How to compare different approaches using classification metrics

---

# 🚀 Future Improvements

Possible future improvements include:

* Hyperparameter tuning using GridSearchCV
* Cross-validation
* Pruning and deeper tree analysis
* Comparing Decision Tree with Random Forest
* Comparing different class-weight strategies
* Building an interactive prediction application

---

# 📌 Conclusion

This project provides a practical implementation of **Decision Tree Classification** using two different datasets.

The first dataset focuses on the standard Decision Tree workflow using student performance information. The second dataset extends the implementation by addressing **class imbalance** through Random Oversampling, SMOTE, and Random Undersampling.

The project helped strengthen practical understanding of **tree-based classification, model evaluation, feature importance, and imbalanced-data handling**.

---


⭐ This repository is part of my **Machine Learning Practical Learning Series**.
