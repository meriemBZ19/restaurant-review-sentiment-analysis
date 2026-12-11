"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : predict_fresh.py
Purpose     : Deliverable 2 of the business case - label the FRESH customer
              reviews as positive / negative, produce the call-back list for
              the support team and (optionally) validate the labels against
              the hidden ground truth.

Usage (after train.py has created outputs/sentiment_model.pkl):
    python predict_fresh.py
    python predict_fresh.py --input my_new_reviews.csv      # any CSV with a "review" column
"""

import argparse

import numpy as np
import pandas as pd

from src.config import (MODEL_PATH, FRESH_REVIEWS_PATH, FRESH_TRUTH_PATH,
                        FRESH_LABELLED_PATH, CALLBACK_LIST_PATH, LABEL_NAMES,
                        POSITIVE, NEGATIVE)
from src.evaluation import classification_metrics, roc_auc_score
from src.pipeline import SentimentPipeline


def label_fresh_reviews(pipeline: SentimentPipeline, reviews: pd.DataFrame) -> pd.DataFrame:
    """
    Predict the sentiment of every fresh review.

    Parameters
    ----------
    pipeline : SentimentPipeline
        A fitted sentiment model.
    reviews : pandas.DataFrame
        Must contain a "review" column (text); a "review_id" column is
        created if it is missing.

    Returns
    -------
    pandas.DataFrame
        Input columns plus: predicted_label (0/1), predicted_sentiment
        ("positive"/"negative"), prob_positive and confidence (the
        probability of the predicted class).
    """
    out = reviews.copy()
    if "review_id" not in out.columns:
        out.insert(0, "review_id", range(1, len(out) + 1))

    prob_pos = pipeline.predict_proba_positive(out["review"])
    out["predicted_label"] = (prob_pos >= 0.5).astype(int)
    out["predicted_sentiment"] = out["predicted_label"].map(LABEL_NAMES)
    out["prob_positive"] = prob_pos.round(4)
    out["confidence"] = np.where(prob_pos >= 0.5, prob_pos, 1 - prob_pos).round(4)
    return out


def make_callback_list(labelled: pd.DataFrame) -> pd.DataFrame:
    """
    Extract the negative reviews the customer-support team must call back.

    The most confidently negative reviews are listed first so that the
    angriest customers are contacted before the borderline ones.

    Parameters
    ----------
    labelled : pandas.DataFrame
        Output of label_fresh_reviews().

    Returns
    -------
    pandas.DataFrame
        Only the reviews predicted negative, sorted by confidence (high to low).
    """
    negatives = labelled[labelled["predicted_label"] == NEGATIVE]
    return negatives.sort_values("confidence", ascending=False)[
        ["review_id", "review", "confidence"]]


def validate_against_truth(labelled: pd.DataFrame, truth_path=FRESH_TRUTH_PATH):
    """
    Compare predicted labels with the reserved ground-truth labels.

    Parameters
    ----------
    labelled : pandas.DataFrame
        Output of label_fresh_reviews().
    truth_path : str or Path
        CSV with columns review_id and label.

    Returns
    -------
    (dict, pandas.DataFrame) or (None, None)
        Metrics dictionary and the merged table (with a "correct" column), or
        (None, None) when no truth file exists.
    """
    try:
        truth = pd.read_csv(truth_path)
    except FileNotFoundError:
        return None, None
    merged = labelled.merge(truth, on="review_id", how="inner")
    merged["correct"] = merged["predicted_label"] == merged["label"]
    metrics = classification_metrics(merged["label"], merged["predicted_label"])
    metrics["auc"] = roc_auc_score(merged["label"], merged["prob_positive"])
    metrics["n"] = int(len(merged))
    return metrics, merged


def main() -> None:
    """Command-line entry point: load model, label reviews, save outputs, print a summary."""
    parser = argparse.ArgumentParser(description="Label fresh restaurant reviews.")
    parser.add_argument("--input", default=str(FRESH_REVIEWS_PATH),
                        help="CSV file with a 'review' column")
    args = parser.parse_args()

    pipeline = SentimentPipeline.load(MODEL_PATH)
    reviews = pd.read_csv(args.input)
    labelled = label_fresh_reviews(pipeline, reviews)

    labelled.to_csv(FRESH_LABELLED_PATH, index=False)
    callbacks = make_callback_list(labelled)
    callbacks.to_csv(CALLBACK_LIST_PATH, index=False)

    n_neg = len(callbacks)
    print(f"Labelled {len(labelled)} reviews: {len(labelled) - n_neg} positive, {n_neg} negative.")
    print(f"Labelled reviews -> {FRESH_LABELLED_PATH}")
    print(f"Call-back list   -> {CALLBACK_LIST_PATH}")

    metrics, _ = validate_against_truth(labelled)
    if metrics:
        neg = metrics["per_class"][NEGATIVE]
        print(f"\nValidation against hidden labels (n={metrics['n']}):")
        print(f"  accuracy={metrics['accuracy']:.3f}  macro-F1={metrics['macro_f1']:.3f}  "
              f"negative recall={neg['recall']:.3f}  negative precision={neg['precision']:.3f}")


if __name__ == "__main__":
    main()
