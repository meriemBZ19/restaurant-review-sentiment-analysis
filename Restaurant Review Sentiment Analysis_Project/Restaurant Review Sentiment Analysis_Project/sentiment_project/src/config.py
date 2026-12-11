"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : src/config.py
Purpose     : Central place for file paths and experiment constants so that
              every script uses exactly the same settings.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folder layout (all paths are resolved relative to the project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------
TRAIN_DATA_PATH = DATA_DIR / "restaurant_reviews.csv"      # labelled reviews
FRESH_REVIEWS_PATH = DATA_DIR / "fresh_reviews.csv"        # unlabelled reviews
FRESH_TRUTH_PATH = DATA_DIR / "fresh_reviews_truth.csv"    # hidden labels, used ONLY for validation

# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------
MODEL_PATH = OUTPUT_DIR / "sentiment_model.pkl"
RESULTS_JSON_PATH = OUTPUT_DIR / "results.json"
FRESH_LABELLED_PATH = OUTPUT_DIR / "fresh_reviews_labelled.csv"
CALLBACK_LIST_PATH = OUTPUT_DIR / "callback_list_negative_reviews.csv"
TEST_ERRORS_PATH = OUTPUT_DIR / "test_set_misclassified.csv"

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------
RANDOM_SEED = 42        # makes every split / shuffle reproducible
TEST_FRACTION = 0.20    # 80 % training, 20 % held-out test
CV_FOLDS = 5            # stratified k-fold cross-validation on the training part
ALPHA_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]   # Laplace/Lidstone smoothing values

# Class labels used everywhere in the project
NEGATIVE = 0
POSITIVE = 1
LABEL_NAMES = {NEGATIVE: "negative", POSITIVE: "positive"}
