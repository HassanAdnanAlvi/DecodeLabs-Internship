# =============================================================================
# PROJECT  : Data Classification Using AI - Iris Dataset
# FILE     : iris_classifier.py
# AUTHOR   : ML Engineer
# PYTHON   : 3.13+
# PURPOSE  : End-to-end beginner-friendly KNN classification pipeline
#            on the classic Iris flower dataset.
# =============================================================================
#
# PIPELINE OVERVIEW:
#   1. Load & explore the Iris dataset
#   2. Preprocess (DataFrame, scaling)
#   3. Train/test split (80/20, stratified)
#   4. Train KNN classifier (K=5)
#   5. Evaluate with Accuracy, Precision, Recall, F1
#   6. Visualize: Confusion Matrix, Scatter Plot, K-Accuracy Curve
#   7. Auto-find best K (1–20) and retrain
#   8. Print professional summary
#
# =============================================================================

# ── Standard library ──────────────────────────────────────────────────────────
import sys
import warnings

# ── Third-party libraries ─────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# scikit-learn: dataset, preprocessing, model, metrics
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Suppress non-critical warnings for cleaner output
warnings.filterwarnings("ignore")


# =============================================================================
# FUNCTION 1 — load_data()
# =============================================================================
def load_data():
    """
    Load the Iris dataset from scikit-learn's built-in datasets.

    Returns
    -------
    iris : sklearn.utils.Bunch
        The raw Iris dataset object containing data, target,
        feature_names, target_names, and DESCR.

    Prints dataset shape, first 5 rows, class names, and feature names.
    """
    print("\n" + "=" * 60)
    print("   DATA CLASSIFICATION USING AI - IRIS DATASET")
    print("=" * 60)
    print("\n--- Dataset Information ---")

    try:
        # Load the built-in Iris dataset
        # Returns a Bunch object (dict-like) with keys:
        #   data         → numpy array of shape (150, 4)
        #   target       → numpy array of shape (150,) with values 0, 1, 2
        #   feature_names → list of 4 feature strings
        #   target_names  → array of 3 class name strings
        iris = load_iris()

        # Build a quick pandas DataFrame just for display
        df_display = pd.DataFrame(
            data=iris.data,
            columns=iris.feature_names
        )
        df_display["species"] = [iris.target_names[t] for t in iris.target]

        # ── Display basic info ────────────────────────────────────────────────
        print(f"Dataset Shape   : {iris.data.shape}  "
              f"({iris.data.shape[0]} samples × {iris.data.shape[1]} features)")
        print(f"\nFirst 5 Rows:\n{df_display.head()}")
        print(f"\nClass Names   : {iris.target_names}")
        print(f"Feature Names : {iris.feature_names}")
        print(f"Total Samples : {len(iris.data)}")
        print(f"Classes       : {len(iris.target_names)} "
              f"({', '.join(iris.target_names)})")

        return iris

    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        sys.exit(1)


# =============================================================================
# FUNCTION 2 — preprocess_data()
# =============================================================================
def preprocess_data(iris):
    """
    Convert raw iris data into a pandas DataFrame, separate features
    from the target label, and standardise the features with StandardScaler.

    Why scale?
    ----------
    KNN is a distance-based algorithm. Features on larger scales would
    dominate the distance calculation. StandardScaler transforms each
    feature to zero mean and unit variance, ensuring all features
    contribute equally to the distance metric.

    Parameters
    ----------
    iris : sklearn.utils.Bunch
        Raw dataset loaded by load_data().

    Returns
    -------
    X_scaled : numpy.ndarray, shape (150, 4)
        Feature matrix after StandardScaler transformation.
    y : numpy.ndarray, shape (150,)
        Target labels (0, 1, 2 → Setosa, Versicolor, Virginica).
    scaler : StandardScaler
        Fitted scaler (needed if you later want to transform new data).
    feature_names : list of str
        Column names for reference.
    """
    print("\n--- Data Preprocessing ---")

    try:
        # ── Step 1: Build a DataFrame with proper column names ────────────────
        df = pd.DataFrame(
            data=iris.data,
            columns=iris.feature_names
        )
        # Attach the integer target column
        df["target"] = iris.target

        print(f"DataFrame created  : {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"Missing values     : {df.isnull().sum().sum()} (none expected)")

        # ── Step 2: Separate features (X) from target (y) ────────────────────
        # X → all columns EXCEPT 'target'
        # y → only the 'target' column
        X = df.drop(columns=["target"]).values   # shape: (150, 4)
        y = df["target"].values                   # shape: (150,)

        feature_names = iris.feature_names

        print(f"Features shape     : {X.shape}")
        print(f"Target shape       : {y.shape}")

        # ── Step 3: Apply StandardScaler ─────────────────────────────────────
        # fit_transform() computes mean & std on X, then transforms it
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Verify: scaled features should have ~0 mean and ~1 std
        print(f"Scaling done       : mean ≈ {X_scaled.mean():.4f}, "
              f"std ≈ {X_scaled.std():.4f}")

        return X_scaled, y, scaler, feature_names

    except Exception as e:
        print(f"[ERROR] Preprocessing failed: {e}")
        sys.exit(1)


# =============================================================================
# FUNCTION 3 — split_data()
# =============================================================================
def split_data(X_scaled, y, test_size=0.20, random_state=42):
    """
    Split the dataset into training (80%) and testing (20%) subsets.

    Parameters
    ----------
    X_scaled : numpy.ndarray
        Scaled feature matrix.
    y : numpy.ndarray
        Target labels.
    test_size : float, default 0.20
        Proportion of samples reserved for testing.
    random_state : int, default 42
        Seed for reproducibility — same split every run.

    Why stratify?
    -------------
    stratify=y ensures that both the train and test sets contain
    roughly the same class proportions as the full dataset
    (50 samples per class → each split stays balanced).

    Returns
    -------
    X_train, X_test, y_train, y_test : numpy.ndarray splits
    """
    print("\n--- Data Splitting ---")

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled,
            y,
            test_size=test_size,        # 20% for testing
            random_state=random_state,  # reproducibility
            stratify=y                  # preserve class balance
        )

        print(f"Total samples      : {len(y)}")
        print(f"Training samples   : {len(y_train)} "
              f"({100 * len(y_train) / len(y):.0f}%)")
        print(f"Testing  samples   : {len(y_test)} "
              f"({100 * len(y_test) / len(y):.0f}%)")

        return X_train, X_test, y_train, y_test

    except Exception as e:
        print(f"[ERROR] Data splitting failed: {e}")
        sys.exit(1)


# =============================================================================
# FUNCTION 4 — train_model()
# =============================================================================
def train_model(X_train, y_train, k=5):
    """
    Instantiate and train a K-Nearest Neighbors (KNN) classifier.

    How KNN works:
    --------------
    For a new sample, KNN looks at the K closest training samples
    (using Euclidean distance by default) and assigns the majority class
    among those K neighbours.

    Parameters
    ----------
    X_train : numpy.ndarray
        Scaled training features.
    y_train : numpy.ndarray
        Training labels.
    k : int, default 5
        Number of neighbours to consider.
        - Small K → low bias, high variance (overfits to noise)
        - Large K → high bias, low variance (smoother boundary)

    Returns
    -------
    model : KNeighborsClassifier
        The trained classifier.
    """
    print(f"\n--- Training KNN Classifier (K={k}) ---")

    try:
        # Create the KNN model
        model = KNeighborsClassifier(
            n_neighbors=k,          # number of neighbours
            metric="euclidean",     # distance function
            weights="uniform"       # all neighbours vote equally
        )

        # Fit (train) the model on the training data
        # KNN is lazy — it memorises X_train, computes distances at predict time
        model.fit(X_train, y_train)

        print(f"Model              : KNeighborsClassifier(k={k})")
        print(f"Training samples   : {len(y_train)}")
        print("Training complete  : ✓")

        return model

    except Exception as e:
        print(f"[ERROR] Model training failed: {e}")
        sys.exit(1)


# =============================================================================
# FUNCTION 5 — evaluate_model()
# =============================================================================
def evaluate_model(model, X_test, y_test, iris, k=5):
    """
    Generate predictions on the test set and compute classification metrics.

    Metrics explained:
    ------------------
    Accuracy  : fraction of all predictions that are correct.
    Precision : of all samples predicted as class C, how many truly are C?
                (how trustworthy are positive predictions?)
    Recall    : of all true class C samples, how many did the model catch?
                (how complete is the detection?)
    F1 Score  : harmonic mean of Precision and Recall — balances both.
    All reported as weighted averages across the three Iris classes.

    Parameters
    ----------
    model     : trained KNeighborsClassifier
    X_test    : numpy.ndarray — scaled test features
    y_test    : numpy.ndarray — true test labels
    iris      : sklearn.utils.Bunch — for class names
    k         : int — current K value (for display)

    Returns
    -------
    y_pred    : numpy.ndarray — predicted labels
    metrics   : dict with keys accuracy, precision, recall, f1
    """
    print(f"\n--- Model Evaluation (K={k}) ---")

    try:
        # Generate predictions for every test sample
        y_pred = model.predict(X_test)

        # ── Compute metrics ───────────────────────────────────────────────────
        accuracy  = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted",
                                    zero_division=0)
        recall    = recall_score(y_test, y_pred, average="weighted",
                                 zero_division=0)
        f1        = f1_score(y_test, y_pred, average="weighted",
                             zero_division=0)

        # Print the metrics with aligned formatting
        print(f"  Accuracy   : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
        print(f"  Precision  : {precision:.4f}")
        print(f"  Recall     : {recall:.4f}")
        print(f"  F1 Score   : {f1:.4f}")

        # Class-by-class correct/total for extra insight
        print("\n  Per-class prediction breakdown:")
        for idx, class_name in enumerate(iris.target_names):
            mask = y_test == idx
            if mask.sum() > 0:
                class_acc = accuracy_score(y_test[mask], y_pred[mask])
                print(f"    {class_name:12s}: {mask.sum():2d} samples  "
                      f"→ accuracy {class_acc:.4f}")

        metrics = {
            "accuracy" : accuracy,
            "precision": precision,
            "recall"   : recall,
            "f1"       : f1,
        }

        return y_pred, metrics

    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        sys.exit(1)


# =============================================================================
# FUNCTION 6 — plot_results()
# =============================================================================
def plot_results(iris, X_scaled, y, y_test, y_pred, k_values, k_accuracies,
                 best_k, feature_names):
    """
    Generate and save three publication-quality visualisation plots:

    Plot 1 — Confusion Matrix Heatmap
        Shows how often each class was predicted correctly or mis-classified.
        Rows = true class, Columns = predicted class.
        Perfect classifier → diagonal matrix.

    Plot 2 — Feature Scatter Plot (first two features)
        Visualises the full dataset using only Sepal Length vs Sepal Width.
        Each point is coloured by its true species label.
        Provides an intuitive feel for class separability.

    Plot 3 — K vs Accuracy Comparison
        Line chart of test accuracy for K ∈ [1, 20].
        Helps identify the elbow point (best K) visually.

    Parameters
    ----------
    iris           : sklearn.utils.Bunch
    X_scaled       : numpy.ndarray — full scaled feature matrix
    y              : numpy.ndarray — full target labels
    y_test         : numpy.ndarray — true test labels
    y_pred         : numpy.ndarray — predicted labels from best model
    k_values       : list[int]     — [1 … 20]
    k_accuracies   : list[float]   — accuracy for each K
    best_k         : int
    feature_names  : list[str]

    Saves
    -----
    confusion_matrix.png
    feature_scatter_plot.png
    k_accuracy_comparison.png
    """
    print("\n--- Generating Visualisations ---")

    # ── Shared plot style ─────────────────────────────────────────────────────
    plt.rcParams.update({
        "figure.dpi"     : 120,
        "font.size"      : 11,
        "axes.titlesize" : 13,
        "axes.labelsize" : 11,
    })
    palette = ["#4C72B0", "#DD8452", "#55A868"]   # Blue, Orange, Green

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 1: Confusion Matrix Heatmap
    # ─────────────────────────────────────────────────────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(7, 5))

        # Compute the confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        # Draw a colour-coded heatmap with annotations
        sns.heatmap(
            cm,
            annot=True,          # show counts in each cell
            fmt="d",             # integer format
            cmap="Blues",        # blue colour scale
            xticklabels=iris.target_names,
            yticklabels=iris.target_names,
            linewidths=0.5,
            ax=ax
        )

        ax.set_title(f"Confusion Matrix  (K={best_k})", pad=14)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        plt.close(fig)
        print("  ✓ confusion_matrix.png saved")

    except Exception as e:
        print(f"  [WARNING] Confusion matrix plot failed: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 2: Feature Scatter Plot (Sepal Length vs Sepal Width)
    # ─────────────────────────────────────────────────────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(8, 5))

        # Plot each class as a separate scatter series
        for class_idx, (class_name, colour) in enumerate(
                zip(iris.target_names, palette)):
            mask = y == class_idx
            ax.scatter(
                X_scaled[mask, 0],   # feature 0: sepal length (scaled)
                X_scaled[mask, 1],   # feature 1: sepal width  (scaled)
                label=class_name,
                color=colour,
                alpha=0.75,
                edgecolors="white",
                linewidths=0.4,
                s=65
            )

        ax.set_title("Iris Feature Scatter Plot\n"
                     f"({feature_names[0]}  vs  {feature_names[1]})")
        ax.set_xlabel(f"{feature_names[0]} (scaled)")
        ax.set_ylabel(f"{feature_names[1]} (scaled)")
        ax.legend(title="Species", framealpha=0.85)
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig("feature_scatter_plot.png")
        plt.close(fig)
        print("  ✓ feature_scatter_plot.png saved")

    except Exception as e:
        print(f"  [WARNING] Scatter plot failed: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOT 3: K vs Accuracy Comparison
    # ─────────────────────────────────────────────────────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(9, 5))

        # Draw the accuracy line
        ax.plot(
            k_values,
            k_accuracies,
            marker="o",
            color="#4C72B0",
            linewidth=2,
            markersize=7,
            label="Test Accuracy"
        )

        # Highlight the best K with a vertical dashed line
        best_acc = k_accuracies[best_k - 1]
        ax.axvline(
            x=best_k,
            color="#C44E52",
            linestyle="--",
            linewidth=1.8,
            label=f"Best K = {best_k}  (acc = {best_acc:.4f})"
        )
        # Annotate the best point
        ax.annotate(
            f"  K={best_k}\n  acc={best_acc:.3f}",
            xy=(best_k, best_acc),
            xytext=(best_k + 0.6, best_acc - 0.015),
            fontsize=9,
            color="#C44E52"
        )

        ax.set_title("KNN Accuracy vs Number of Neighbours (K)")
        ax.set_xlabel("K  (Number of Neighbours)")
        ax.set_ylabel("Test Accuracy")
        ax.set_xticks(k_values)
        ax.set_ylim(
            max(0, min(k_accuracies) - 0.05),
            min(1.05, max(k_accuracies) + 0.05)
        )
        ax.legend(framealpha=0.85)
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig("k_accuracy_comparison.png")
        plt.close(fig)
        print("  ✓ k_accuracy_comparison.png saved")

    except Exception as e:
        print(f"  [WARNING] K-accuracy plot failed: {e}")


# =============================================================================
# HELPER — find_best_k()
# =============================================================================
def find_best_k(X_train, y_train, X_test, y_test, k_range=range(1, 21)):
    """
    Iterate K from 1 to 20, train a KNN model for each value, record the
    test accuracy, and identify the K that maximises accuracy.

    If multiple K values share the same maximum accuracy, the smallest K
    is preferred (simpler model principle / Occam's razor).

    Parameters
    ----------
    X_train, y_train : training split
    X_test,  y_test  : testing split
    k_range          : iterable of K values to try

    Returns
    -------
    best_k       : int
    k_values     : list[int]
    k_accuracies : list[float]
    """
    print("\n--- Finding Best K (1 to 20) ---")

    k_values     = []
    k_accuracies = []

    try:
        for k in k_range:
            # Train a fresh KNN model for this K
            knn = KNeighborsClassifier(
                n_neighbors=k,
                metric="euclidean",
                weights="uniform"
            )
            knn.fit(X_train, y_train)

            # Measure accuracy on the held-out test set
            acc = accuracy_score(y_test, knn.predict(X_test))

            k_values.append(k)
            k_accuracies.append(acc)

            print(f"  K={k:2d}  →  Accuracy: {acc:.4f}")

        # The best K is the one with the highest accuracy
        # argmax returns the position of the maximum value
        best_k = k_values[int(np.argmax(k_accuracies))]
        print(f"\n  ✓ Best K = {best_k}  "
              f"(Accuracy = {max(k_accuracies):.4f})")

        return best_k, k_values, k_accuracies

    except Exception as e:
        print(f"[ERROR] Best-K search failed: {e}")
        sys.exit(1)


# =============================================================================
# FUNCTION 7 — main()
# =============================================================================
def main():
    """
    Orchestrates the full ML pipeline:

      1.  load_data()          → load & display dataset info
      2.  preprocess_data()    → DataFrame, scale features
      3.  split_data()         → 80/20 stratified split
      4.  train_model(k=5)     → baseline KNN with K=5
      5.  evaluate_model()     → accuracy, precision, recall, F1
      6.  find_best_k(1–20)    → grid search over K
      7.  train_model(best_k)  → retrain with optimal K
      8.  evaluate_model()     → re-evaluate best model
      9.  plot_results()       → 3 saved PNG visualisations
      10. Print final summary
    """

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    iris = load_data()

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    X_scaled, y, scaler, feature_names = preprocess_data(iris)

    # ── Step 3: Split ─────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = split_data(
        X_scaled, y, test_size=0.20, random_state=42
    )

    # ── Step 4: Train baseline model (K=5) ───────────────────────────────────
    baseline_model = train_model(X_train, y_train, k=5)

    # ── Step 5: Evaluate baseline ─────────────────────────────────────────────
    y_pred_baseline, baseline_metrics = evaluate_model(
        baseline_model, X_test, y_test, iris, k=5
    )

    # ── Step 6: Find best K ───────────────────────────────────────────────────
    best_k, k_values, k_accuracies = find_best_k(
        X_train, y_train, X_test, y_test
    )

    # ── Step 7: Retrain with best K ───────────────────────────────────────────
    print(f"\n--- Retraining with Best K={best_k} ---")
    best_model = train_model(X_train, y_train, k=best_k)

    # ── Step 8: Evaluate best model ───────────────────────────────────────────
    y_pred_best, best_metrics = evaluate_model(
        best_model, X_test, y_test, iris, k=best_k
    )

    # ── Step 9: Visualise ─────────────────────────────────────────────────────
    plot_results(
        iris        = iris,
        X_scaled    = X_scaled,
        y           = y,
        y_test      = y_test,
        y_pred      = y_pred_best,
        k_values    = k_values,
        k_accuracies= k_accuracies,
        best_k      = best_k,
        feature_names = feature_names
    )

    # ── Step 10: Professional Summary ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("                    FINAL SUMMARY")
    print("=" * 60)
    print(f"  Total Samples      : {len(y)}")
    print(f"  Training Samples   : {len(y_train)}")
    print(f"  Testing  Samples   : {len(y_test)}")
    print(f"  Best K             : {best_k}")
    print(f"  Accuracy           : {best_metrics['accuracy']:.4f}  "
          f"({best_metrics['accuracy'] * 100:.2f}%)")
    print(f"  Precision          : {best_metrics['precision']:.4f}")
    print(f"  Recall             : {best_metrics['recall']:.4f}")
    print(f"  F1 Score           : {best_metrics['f1']:.4f}")
    print("=" * 60)
    print("\nGenerated files:")
    print("  📊 confusion_matrix.png")
    print("  🌸 feature_scatter_plot.png")
    print("  📈 k_accuracy_comparison.png")
    print("\n✅ Pipeline complete!\n")


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    # This block executes only when the script is run directly,
    # not when it is imported as a module.
    main()
