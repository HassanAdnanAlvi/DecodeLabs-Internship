# 🌸 Data Classification Using AI — Iris Dataset

A complete beginner-friendly Machine Learning project that classifies Iris flower species using the K-Nearest Neighbors (KNN) algorithm.

---

## 📌 Project Overview

This project demonstrates a full end-to-end Machine Learning pipeline:

- Loading and exploring a real-world dataset
- Preprocessing and scaling features
- Splitting data into training and testing sets
- Training a K-Nearest Neighbors classifier
- Evaluating model performance with standard metrics
- Automatically finding the optimal K value
- Visualizing results with professional plots

It is designed to be beginner-friendly with detailed comments explaining every step.

---

## 🌿 Dataset Description

The **Iris Dataset** is one of the most famous datasets in Machine Learning and statistics.

| Property        | Details                              |
|----------------|--------------------------------------|
| Source          | `sklearn.datasets.load_iris()`       |
| Total Samples   | 150                                  |
| Features        | 4 (sepal length, sepal width, petal length, petal width) |
| Target Classes  | 3 (Setosa, Versicolor, Virginica)    |
| Class Balance   | 50 samples per class (balanced)      |

The goal is to predict the **species** of an Iris flower based on its four measurements.

---

## 🛠️ Technologies Used

| Library         | Purpose                              |
|----------------|--------------------------------------|
| Python 3.13     | Programming language                 |
| pandas          | Data manipulation and DataFrames     |
| numpy           | Numerical computations               |
| matplotlib      | Plotting and visualization           |
| seaborn         | Statistical data visualization       |
| scikit-learn    | ML algorithms and evaluation tools   |

---

## ⚙️ Installation

### 1. Clone or Download the Project

```bash
git clone https://github.com/yourusername/iris-classifier.git
cd iris-classifier
```

Or simply place `iris_classifier.py` and `requirements.txt` in the same folder.

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Execution Steps

```bash
python iris_classifier.py
```

That's it! The script will:

1. Load and display dataset information
2. Preprocess and scale the data
3. Train a KNN classifier with K=5
4. Evaluate and print performance metrics
5. Search for the best K (1–20)
6. Retrain with optimal K
7. Save three visualization plots as `.png` files
8. Print a final professional summary

---

## 📊 Sample Output

```
============================================================
       DATA CLASSIFICATION USING AI - IRIS DATASET
============================================================

--- Dataset Information ---
Dataset Shape: (150, 4)

First 5 Rows:
   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)
0                5.1               3.5                1.4               0.2
1                4.9               3.0                1.4               0.2
2                4.7               3.2                1.3               0.2
3                4.6               3.1                1.5               0.2
4                5.0               3.6                1.4               0.2

Class Names: ['setosa' 'versicolor' 'virginica']
Feature Names: ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

--- Model Evaluation (K=5) ---
Accuracy  : 1.0000
Precision : 1.0000
Recall    : 1.0000
F1 Score  : 1.0000

--- Finding Best K (1 to 20) ---
K= 1 → Accuracy: 0.9667
K= 2 → Accuracy: 0.9667
...
K= 5 → Accuracy: 1.0000
...
Best K = 5 with Accuracy = 1.0000

============================================================
                    FINAL SUMMARY
============================================================
  Total Samples      : 150
  Training Samples   : 120
  Testing Samples    : 30
  Best K             : 5
  Accuracy           : 1.0000
  Precision          : 1.0000
  Recall             : 1.0000
  F1 Score           : 1.0000
============================================================
```

### Generated Plots

| File                         | Description                              |
|-----------------------------|------------------------------------------|
| `confusion_matrix.png`       | Heatmap of predicted vs actual classes   |
| `feature_scatter_plot.png`   | Scatter plot of first two features       |
| `k_accuracy_comparison.png`  | Accuracy vs K value (1–20)               |

---

## 🚀 Future Improvements

1. **Try Other Classifiers** — Compare KNN with Decision Trees, SVM, Random Forest, and Logistic Regression
2. **Cross-Validation** — Use k-fold cross-validation for more robust evaluation
3. **Hyperparameter Tuning** — Use `GridSearchCV` to tune distance metrics and weights
4. **Web Interface** — Build a simple Flask or Streamlit app for live predictions
5. **More Datasets** — Apply the same pipeline to other classification datasets (e.g., Wine, Breast Cancer)
6. **Feature Engineering** — Explore feature importance and dimensionality reduction with PCA
7. **Pipeline Object** — Wrap preprocessing + model into a `sklearn.Pipeline` for production readiness
8. **Export Model** — Save the trained model using `joblib` for reuse

---

## 📁 Project Structure

```
iris_classifier_project/
│
├── iris_classifier.py      ← Main Python source code
├── requirements.txt        ← Python dependencies
├── README.md               ← Project documentation
│
└── (generated on run)
    ├── confusion_matrix.png
    ├── feature_scatter_plot.png
    └── k_accuracy_comparison.png
```

---

## 📄 License

This project is open-source and free to use for educational purposes.
