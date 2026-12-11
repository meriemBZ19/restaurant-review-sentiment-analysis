"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : src/evaluation.py
Purpose     : Data splitting, cross-validation folds, evaluation metrics and
              plotting helpers.  All metrics are written from scratch with
              NumPy so the maths is visible in the source code.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # draw to files, no display needed
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def stratified_split(y, test_fraction: float, seed: int):
    """
    Split indices into a training and a test part, keeping the class ratio.

    Parameters
    ----------
    y : array-like
        Class label of every review.
    test_fraction : float
        Share of every class that goes to the test set (e.g. 0.2).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    (ndarray, ndarray)
        Training indices and test indices (disjoint).
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_fraction))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    train_idx, test_idx = np.array(train_idx), np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def stratified_kfold(y, n_folds: int, seed: int):
    """
    Generate stratified k-fold (train_idx, validation_idx) pairs.

    Parameters
    ----------
    y : array-like
        Class label of every review in the training set.
    n_folds : int
        Number of folds, k.
    seed : int
        Random seed for reproducibility.

    Yields
    ------
    (ndarray, ndarray)
        Indices used to train and indices used to validate in each fold.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, item in enumerate(idx):          # deal indices round-robin into folds
            folds[i % n_folds].append(item)
    all_idx = np.arange(len(y))
    for k in range(n_folds):
        val = np.array(sorted(folds[k]))
        train = np.setdiff1d(all_idx, val)
        yield train, val


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def confusion_matrix(y_true, y_pred, labels=(0, 1)) -> np.ndarray:
    """
    Count how often each true class was predicted as each class.

    Parameters
    ----------
    y_true, y_pred : array-like
        True and predicted labels.
    labels : tuple
        Order of the classes in the matrix.

    Returns
    -------
    ndarray, shape (n_labels, n_labels)
        Rows = true class, columns = predicted class.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            cm[i, j] = int(np.sum((y_true == t) & (y_pred == p)))
    return cm


def classification_metrics(y_true, y_pred, labels=(0, 1)) -> dict:
    """
    Compute accuracy plus per-class and macro-averaged precision/recall/F1.

    Parameters
    ----------
    y_true, y_pred : array-like
        True and predicted labels.
    labels : tuple
        Class labels, in the same order as the confusion matrix.

    Returns
    -------
    dict
        {"accuracy", "per_class": {label: {...}}, "macro_precision",
         "macro_recall", "macro_f1", "confusion_matrix"}
    """
    cm = confusion_matrix(y_true, y_pred, labels)
    total = cm.sum()
    per_class = {}
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[int(lab)] = {"precision": precision, "recall": recall, "f1": f1,
                               "support": int(cm[i, :].sum())}
    return {
        "accuracy": float(np.trace(cm) / total) if total else 0.0,
        "per_class": per_class,
        "macro_precision": float(np.mean([v["precision"] for v in per_class.values()])),
        "macro_recall": float(np.mean([v["recall"] for v in per_class.values()])),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "confusion_matrix": cm.tolist(),
    }


def roc_auc_score(y_true, scores, positive_label=1) -> float:
    """
    Area under the ROC curve via the rank-sum (Mann-Whitney U) formula.

    AUC is the probability that a randomly chosen positive review receives a
    higher score than a randomly chosen negative review.

    Parameters
    ----------
    y_true : array-like
        True labels.
    scores : array-like
        Model score for the positive class (e.g. P(positive | review)).
    positive_label : int
        Which label counts as "positive".

    Returns
    -------
    float
        AUC between 0 and 1 (0.5 = random guessing).
    """
    y_true = np.asarray(y_true) == positive_label
    scores = np.asarray(scores, dtype=float)
    n_pos, n_neg = y_true.sum(), (~y_true).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks handle tied scores correctly.
    order = scores.argsort()
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def wilson_interval(n_correct: int, n_total: int, z: float = 1.96):
    """
    95 % Wilson score confidence interval for an accuracy (a proportion).

    Useful when the evaluation set is small (e.g. 60 fresh reviews), because
    it shows how uncertain the measured accuracy really is.

    Parameters
    ----------
    n_correct : int
        Number of correctly labelled reviews.
    n_total : int
        Number of reviews evaluated.
    z : float
        Normal quantile (1.96 gives a 95 % interval).

    Returns
    -------
    (float, float)
        Lower and upper bound of the interval.
    """
    p_hat = n_correct / n_total
    centre = (p_hat + z * z / (2 * n_total)) / (1 + z * z / n_total)
    half = z * np.sqrt(p_hat * (1 - p_hat) / n_total + z * z / (4 * n_total ** 2)) / (1 + z * z / n_total)
    return float(centre - half), float(centre + half)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, class_names, title, path):
    """
    Save a labelled confusion-matrix heat-map as a PNG.

    Parameters
    ----------
    cm : array-like, shape (2, 2)
        Confusion matrix (rows = true, columns = predicted).
    class_names : list of str
        Names shown on the axes.
    title : str
        Figure title.
    path : str or Path
        Output PNG path.
    """
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=11)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_bar(labels, values, title, ylabel, path, ylim=None, highlight=None):
    """
    Save a simple bar chart (used for the ablation study).

    Parameters
    ----------
    labels : list of str
        Bar labels.
    values : list of float
        Bar heights.
    title, ylabel : str
        Chart title and y-axis label.
    path : str or Path
        Output PNG path.
    ylim : tuple, optional
        Fixed y-axis limits.
    highlight : int, optional
        Index of a bar to colour differently (the selected configuration).
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    colours = ["#4C72B0"] * len(values)
    if highlight is not None:
        colours[highlight] = "#DD8452"
    ax.bar(range(len(values)), values, color=colours)
    ax.set_xticks(range(len(values)), labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    if ylim:
        ax.set_ylim(*ylim)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_alpha_curve(alphas, scores, title, path):
    """
    Save a line chart of cross-validated score against the smoothing value.

    Parameters
    ----------
    alphas : list of float
        Smoothing values tried.
    scores : list of float
        Mean CV macro-F1 for each alpha.
    title : str
        Figure title.
    path : str or Path
        Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(alphas, scores, marker="o", color="#4C72B0")
    ax.set_xscale("log")
    ax.set_xlabel("Smoothing parameter alpha (log scale)")
    ax.set_ylabel("Mean CV macro-F1")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_top_words(words, scores, title, path):
    """
    Save a horizontal bar chart of the most polarised words.

    Parameters
    ----------
    words : list of str
        Words to show (negative-leaning first, positive-leaning last).
    scores : list of float
        Log-odds of each word (negative = negative word).
    title : str
        Figure title.
    path : str or Path
        Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    colours = ["#C44E52" if s < 0 else "#55A868" for s in scores]
    ax.barh(range(len(words)), scores, color=colours)
    ax.set_yticks(range(len(words)), words, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("log P(word | positive) - log P(word | negative)")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_class_balance_and_length(labels, lengths, path):
    """
    Save a two-panel exploratory figure: class balance and review length.

    Parameters
    ----------
    labels : array-like
        Class label of every review (0/1).
    lengths : array-like
        Word count of every review.
    path : str or Path
        Output PNG path.
    """
    labels, lengths = np.asarray(labels), np.asarray(lengths)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    counts = [int((labels == 0).sum()), int((labels == 1).sum())]
    axes[0].bar(["negative", "positive"], counts, color=["#C44E52", "#55A868"])
    axes[0].set_title("Class distribution", fontsize=11)
    axes[0].set_ylabel("Number of reviews")
    for i, v in enumerate(counts):
        axes[0].text(i, v, str(v), ha="center", va="bottom")
    axes[1].hist([lengths[labels == 0], lengths[labels == 1]], bins=15,
                 color=["#C44E52", "#55A868"], label=["negative", "positive"])
    axes[1].set_title("Review length (words)", fontsize=11)
    axes[1].set_xlabel("Words per review")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
