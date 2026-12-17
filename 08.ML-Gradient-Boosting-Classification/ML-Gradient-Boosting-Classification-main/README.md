# Gradient Boosting Classification

## 📌 Overview

This project demonstrates **Gradient Boosting Classification**, a supervised Machine Learning ensemble technique used for classification problems.

Gradient Boosting builds multiple weak learners sequentially. Each new learner focuses on reducing the errors made by the previous learners, and the learners are combined to create a stronger predictive model.

In this practical, Gradient Boosting is applied to the **Breast Cancer dataset** available through Scikit-learn.

---

# 🎯 Project Objective

The main objectives of this practical are:

* Understand Gradient Boosting Classification
* Load and explore the Breast Cancer dataset
* Check missing values and duplicate records
* Analyze target class distribution
* Split the dataset into training and testing sets
* Build a Gradient Boosting classifier
* Perform predictions
* Evaluate the model using classification metrics
* Analyze the confusion matrix
* Generate a classification report

---

# 📊 Dataset

The **Breast Cancer dataset** is loaded using Scikit-learn.

The dataset contains numerical features describing characteristics of breast mass samples and a binary target representing the class.

### Dataset Information

| Item         | Description           |
| ------------ | --------------------- |
| Dataset      | Breast Cancer Dataset |
| Source       | Scikit-learn          |
| Problem Type | Binary Classification |
| Features     | Numerical             |
| Target       | Binary Class          |

---

# 🔄 Project Workflow

```text
Load Dataset
     ↓
Create DataFrame
     ↓
Check Dataset Information
     ↓
Check Missing Values
     ↓
Check Duplicate Values
     ↓
Analyze Target Distribution
     ↓
Visualize Target Distribution
     ↓
Separate Features and Target
     ↓
Train-Test Split
     ↓
Create Gradient Boosting Model
     ↓
Train Model
     ↓
Make Predictions
     ↓
Evaluate Model
     ↓
Confusion Matrix
     ↓
Classification Report
```

---

# 🔹 What is Gradient Boosting?

**Gradient Boosting** is an ensemble Machine Learning technique that combines multiple weak learners to build a stronger model.

The learners are trained **sequentially**. Each new learner attempts to correct or reduce the errors made by the previous learners.

### Simple Representation

```text
Weak Learner 1
      ↓
Identify Errors
      ↓
Weak Learner 2
      ↓
Reduce Previous Errors
      ↓
Weak Learner 3
      ↓
Reduce Remaining Errors
      ↓
Multiple Learners
      ↓
Final Strong Model
```

Gradient Boosting commonly uses decision trees as its weak learners.

---

# ⚙️ Gradient Boosting Model

The model was created using the following parameters:

```python
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
```

### Parameters

| Parameter       | Description                                |
| --------------- | ------------------------------------------ |
| `n_estimators`  | Number of boosting stages / weak learners  |
| `learning_rate` | Controls the contribution of each learner  |
| `max_depth`     | Controls the depth of the individual trees |
| `random_state`  | Provides reproducible results              |

---

# 🔹 Model Training

The Gradient Boosting model was trained using the training data.

```python
gb_model.fit(
    X_train,
    y_train
)
```

---

# 🔮 Prediction

After training, predictions were generated using the test dataset.

```python
y_pred = gb_model.predict(X_test)
```

---

# 📈 Model Evaluation

The model was evaluated using the following classification metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

---

## Accuracy

Accuracy measures the proportion of correctly classified samples out of all test samples.

```python
accuracy = accuracy_score(
    y_test,
    y_pred
)
```

---

## Precision

Precision measures how many of the samples predicted as positive were actually positive.

```python
precision = precision_score(
    y_test,
    y_pred
)
```

---

## Recall

Recall measures how many of the actual positive samples were correctly identified.

```python
recall = recall_score(
    y_test,
    y_pred
)
```

---

## F1 Score

F1 Score combines Precision and Recall into a single metric.

```python
f1 = f1_score(
    y_test,
    y_pred
)
```

---

# 🔲 Confusion Matrix

A confusion matrix shows the correct and incorrect classifications made by the model.

```python
cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)
```

The confusion matrix contains:

* True Positives
* True Negatives
* False Positives
* False Negatives

The confusion matrix was also visualized using Matplotlib.

---

# 📋 Classification Report

The classification report provides detailed metrics for each class.

```python
print(
    classification_report(
        y_test,
        y_pred,
        target_names=data.target_names
    )
)
```

It includes:

* Precision
* Recall
* F1 Score
* Support

---

# 📊 Target Distribution

The target distribution was analyzed before training.

```python
df["target"].value_counts().plot(
    kind="bar"
)

plt.xlabel("Target")
plt.ylabel("Count")
plt.title("Target Distribution")

plt.show()
```

This helps understand the distribution of the two target classes.

---

# 🧠 How Gradient Boosting Works

Gradient Boosting follows an iterative process:

1. Start with an initial weak prediction model.
2. Calculate the errors made by the current model.
3. Train another weak learner to improve those errors.
4. Add the new learner to the existing ensemble.
5. Repeat the process for multiple learners.
6. Combine the learners to produce the final prediction.

The model gradually improves by reducing the errors from previous stages.

---

# 🔄 AdaBoost vs Gradient Boosting

| AdaBoost                                       | Gradient Boosting                      |
| ---------------------------------------------- | -------------------------------------- |
| Boosting ensemble technique                    | Boosting ensemble technique            |
| Focuses more on incorrectly classified samples | Sequentially reduces model errors      |
| Learners are combined sequentially             | Learners are combined sequentially     |
| Uses learner weights                           | Uses gradient-based error optimization |
| Commonly uses weak decision trees              | Commonly uses decision trees           |

Both are **supervised ensemble learning techniques**, but their boosting mechanisms are different.

---

# 📚 Concepts Covered

* Supervised Learning
* Classification
* Ensemble Learning
* Boosting
* Gradient Boosting
* Decision Trees
* Weak Learners
* `n_estimators`
* `learning_rate`
* `max_depth`
* Train-Test Split
* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

---

# 🛠️ Technologies Used

* Python
* Pandas
* Matplotlib
* Scikit-learn
* Jupyter Notebook / Google Colab

---

# 🎓 Key Learning

Through this practical, I learned how **Gradient Boosting** combines multiple sequential learners to build a stronger classification model.

I also learned:

* The basic concept of boosting
* How Gradient Boosting reduces errors step by step
* The role of `n_estimators`
* The role of `learning_rate`
* The role of `max_depth`
* How to evaluate a classification model
* How to interpret a confusion matrix
* How to generate a classification report
* The difference between AdaBoost and Gradient Boosting

---

# 📌 Conclusion

This project demonstrates **Gradient Boosting Classification** using the Breast Cancer dataset.

The complete Machine Learning workflow was implemented, starting from dataset exploration and target analysis to model training, prediction, and evaluation.

Gradient Boosting demonstrates how sequentially trained weak learners can be combined to create a stronger ensemble classification model.

---

