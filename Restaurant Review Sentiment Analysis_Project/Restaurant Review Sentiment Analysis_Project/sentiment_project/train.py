"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : train.py
Purpose     : Run the whole experiment end to end:

    1. load the labelled reviews and explore them
    2. split into training (80 %) and held-out test (20 %) sets
    3. ablation study of the preprocessing steps (5-fold CV on training data)
    4. tune the Naive Bayes smoothing parameter alpha (5-fold CV)
    5. train the final model and evaluate it on the held-out test set
    6. cross-check against scikit-learn and two reference models
    7. error analysis and learning curve
    8. label the FRESH reviews and validate them against the hidden truth

Usage:
    python train.py
Everything printed is also written to outputs/training_log.txt and the
numbers used in the report are saved to outputs/results.json.
"""

import json
import re
import sys

import numpy as np
import pandas as pd

from src import config as C
from src.data_generation import generate_dataset
from src.fresh_reviews import build_fresh_files
from src.evaluation import (stratified_split, stratified_kfold, classification_metrics,
                            roc_auc_score, wilson_interval, plot_confusion_matrix, plot_bar,
                            plot_alpha_curve, plot_top_words,
                            plot_class_balance_and_length)
from src.pipeline import SentimentPipeline
from src.preprocessing import PreprocessConfig, preprocess
from predict_fresh import label_fresh_reviews, make_callback_list, validate_against_truth

CLASS_NAMES = ["negative", "positive"]
LOG_LINES = []


def log(message: str = "") -> None:
    """
    Print a message and remember it so it can be saved to the log file.

    Parameters
    ----------
    message : str
        Text to print.
    """
    print(message)
    LOG_LINES.append(message)


def cross_validate(make_pipeline, texts, labels) -> dict:
    """
    Stratified k-fold cross-validation of a pipeline.

    Parameters
    ----------
    make_pipeline : callable
        Function returning a NEW, unfitted SentimentPipeline for each fold.
    texts : ndarray of str
        Raw training reviews.
    labels : ndarray of int
        Training labels.

    Returns
    -------
    dict
        Mean and standard deviation of accuracy and macro-F1 over the folds.
    """
    accs, f1s = [], []
    for tr, va in stratified_kfold(labels, C.CV_FOLDS, C.RANDOM_SEED):
        pipe = make_pipeline().fit(texts[tr], labels[tr])
        m = classification_metrics(labels[va], pipe.predict(texts[va]))
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
    return {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s))}


def main() -> None:
    """Run the complete experiment (see the module docstring for the steps)."""
    C.OUTPUT_DIR.mkdir(exist_ok=True)
    C.FIGURE_DIR.mkdir(exist_ok=True)
    results = {}

    # ------------------------------------------------------------------ 1. data
    if not C.TRAIN_DATA_PATH.exists():
        generate_dataset().to_csv(C.TRAIN_DATA_PATH, index=False)
    if not C.FRESH_REVIEWS_PATH.exists():
        build_fresh_files()

    df = pd.read_csv(C.TRAIN_DATA_PATH).dropna(subset=["review", "label"])
    df = df.drop_duplicates(subset="review").reset_index(drop=True)
    texts, labels = df["review"].to_numpy(), df["label"].to_numpy().astype(int)

    lengths = df["review"].str.split().str.len()
    log("=" * 72)
    log("1. DATASET")
    log("=" * 72)
    log(f"Reviews: {len(df)}  positive: {(labels == 1).sum()}  negative: {(labels == 0).sum()}")
    log(f"Words per review: mean {lengths.mean():.1f}, min {lengths.min()}, max {lengths.max()}")
    results["dataset"] = {"n": int(len(df)), "n_pos": int((labels == 1).sum()),
                          "n_neg": int((labels == 0).sum()),
                          "len_mean": float(lengths.mean()), "len_min": int(lengths.min()),
                          "len_max": int(lengths.max())}
    plot_class_balance_and_length(labels, lengths, C.FIGURE_DIR / "fig_eda.png")

    # Example of the preprocessing pipeline for the report
    example = "The laksa wasn't good, and the waiter was rude!!! Sooo disappointed :("
    log(f"\nPreprocessing example:\n  raw   : {example}\n  tokens: {preprocess(example)}")
    results["preprocess_example"] = {"raw": example, "tokens": preprocess(example)}

    # ------------------------------------------------------------------ 2. split
    tr_idx, te_idx = stratified_split(labels, C.TEST_FRACTION, C.RANDOM_SEED)
    X_tr_text, y_tr = texts[tr_idx], labels[tr_idx]
    X_te_text, y_te = texts[te_idx], labels[te_idx]
    log(f"\nTrain: {len(tr_idx)} reviews   Test (held out): {len(te_idx)} reviews")
    results["split"] = {"train": int(len(tr_idx)), "test": int(len(te_idx)),
                        "train_pos": int((y_tr == 1).sum()), "test_pos": int((y_te == 1).sum())}

    # ------------------------------------------------------------------ 3. ablation
    log("\n" + "=" * 72)
    log("2. PREPROCESSING ABLATION (5-fold CV on the training set, alpha = 1)")
    log("=" * 72)
    fresh = pd.read_csv(C.FRESH_REVIEWS_PATH)
    truth = pd.read_csv(C.FRESH_TRUTH_PATH)
    fresh_y = fresh.merge(truth, on="review_id")["label"].to_numpy()

    experiments = [
        ("tokens only",          PreprocessConfig(False, False, False), (1, 1)),
        ("+ stop-words",         PreprocessConfig(True,  False, False), (1, 1)),
        ("+ stop + stemming",    PreprocessConfig(True,  True,  False), (1, 1)),
        ("+ stop + negation",    PreprocessConfig(True,  False, True),  (1, 1)),
        ("+ stop + stem + neg",  PreprocessConfig(True,  True,  True),  (1, 1)),
        ("stop + neg + bigrams", PreprocessConfig(True,  False, True),  (1, 2)),
    ]
    ablation = []
    log(f"{'configuration':<24}{'vocab':>7}{'CV acc':>14}{'CV macro-F1':>14}{'test acc':>10}{'fresh acc':>11}")
    for name, cfg, ngram in experiments:
        make = lambda cfg=cfg, ngram=ngram: SentimentPipeline(cfg, alpha=1.0, ngram_range=ngram)
        cv = cross_validate(make, X_tr_text, y_tr)
        pipe = make().fit(X_tr_text, y_tr)                 # for the secondary test/fresh columns only
        test_acc = classification_metrics(y_te, pipe.predict(X_te_text))["accuracy"]
        fresh_acc = classification_metrics(fresh_y, pipe.predict(fresh["review"]))["accuracy"]
        ablation.append({"name": name, "config": cfg.as_dict(), "ngram": list(ngram),
                         "vocab": len(pipe.bow.vocabulary_), **cv,
                         "test_acc": test_acc, "fresh_acc": fresh_acc})
        log(f"{name:<24}{len(pipe.bow.vocabulary_):>7}"
            f"{cv['acc_mean']:>8.3f}+-{cv['acc_std']:.3f}{cv['f1_mean']:>9.3f}+-{cv['f1_std']:.3f}"
            f"{test_acc:>10.3f}{fresh_acc:>11.3f}")

    # Selection rule: best CV macro-F1; among configurations within 0.002 of the
    # best, prefer the simplest (earliest in the list).  Test/fresh data are NOT used.
    best_f1 = max(a["f1_mean"] for a in ablation)
    best_i = next(i for i, a in enumerate(ablation) if a["f1_mean"] >= best_f1 - 0.002)
    chosen = ablation[best_i]
    chosen_cfg = PreprocessConfig(**chosen["config"])
    chosen_ngram = tuple(chosen["ngram"])
    log(f"\nSelected configuration (by CV macro-F1 only): {chosen['name']}")
    results["ablation"], results["chosen"] = ablation, {"index": best_i, "name": chosen["name"]}
    plot_bar([a["name"] for a in ablation], [a["f1_mean"] for a in ablation],
             "Preprocessing ablation: 5-fold CV macro-F1", "Macro-F1",
             C.FIGURE_DIR / "fig_ablation.png", ylim=(0.5, 1.0), highlight=best_i)

    # ------------------------------------------------------------------ 4. alpha
    log("\n" + "=" * 72)
    log("3. TUNING THE SMOOTHING PARAMETER ALPHA (5-fold CV)")
    log("=" * 72)
    alpha_rows = []
    for a in C.ALPHA_GRID:
        cv = cross_validate(lambda a=a: SentimentPipeline(chosen_cfg, alpha=a, ngram_range=chosen_ngram),
                            X_tr_text, y_tr)
        alpha_rows.append({"alpha": a, **cv})
        log(f"alpha={a:<6} CV acc={cv['acc_mean']:.4f}  CV macro-F1={cv['f1_mean']:.4f}")
    best_alpha = max(alpha_rows, key=lambda r: (round(r["f1_mean"], 6), -abs(np.log(r["alpha"]))))["alpha"]
    log(f"Best alpha: {best_alpha}")
    results["alpha_search"], results["best_alpha"] = alpha_rows, best_alpha
    plot_alpha_curve([r["alpha"] for r in alpha_rows], [r["f1_mean"] for r in alpha_rows],
                     "Effect of smoothing on cross-validated macro-F1", C.FIGURE_DIR / "fig_alpha.png")

    # ------------------------------------------------------------------ 5. final model
    log("\n" + "=" * 72)
    log("4. FINAL MODEL: HELD-OUT TEST SET")
    log("=" * 72)
    model = SentimentPipeline(chosen_cfg, alpha=best_alpha, ngram_range=chosen_ngram).fit(X_tr_text, y_tr)
    model.save(C.MODEL_PATH)
    pred_te = model.predict(X_te_text)
    prob_te = model.predict_proba_positive(X_te_text)
    m_test = classification_metrics(y_te, pred_te)
    m_test["auc"] = roc_auc_score(y_te, prob_te)
    k_test = int(round(m_test["accuracy"] * len(y_te)))
    m_test["acc_ci"] = wilson_interval(k_test, len(y_te))
    log(f"Vocabulary size: {len(model.bow.vocabulary_)}")
    log(f"Accuracy {m_test['accuracy']:.4f} (95% CI {m_test['acc_ci'][0]:.3f}-{m_test['acc_ci'][1]:.3f}) | "
        f"macro-F1 {m_test['macro_f1']:.4f} | AUC {m_test['auc']:.4f}")
    for lab in (C.NEGATIVE, C.POSITIVE):
        pc = m_test["per_class"][lab]
        log(f"  {C.LABEL_NAMES[lab]:<9} precision {pc['precision']:.3f}  recall {pc['recall']:.3f}  "
            f"F1 {pc['f1']:.3f}  (n={pc['support']})")
    log(f"Confusion matrix [rows=true neg/pos, cols=pred neg/pos]: {m_test['confusion_matrix']}")
    results["test"], results["vocab_size"] = m_test, len(model.bow.vocabulary_)
    plot_confusion_matrix(m_test["confusion_matrix"], CLASS_NAMES, "Held-out test set",
                          C.FIGURE_DIR / "fig_cm_test.png")

    # ---- most polarised words
    odds = model.model.log_odds_per_word()
    names = np.array(model.bow.feature_names_)
    order = np.argsort(odds)
    top_neg, top_pos = order[:12], order[::-1][:12]
    plot_top_words(list(names[top_neg]) + list(names[top_pos][::-1]),
                   list(odds[top_neg]) + list(odds[top_pos][::-1]),
                   "Most polarised words learned by the model", C.FIGURE_DIR / "fig_top_words.png")
    results["top_negative_words"] = [(str(names[i]), float(odds[i])) for i in top_neg]
    results["top_positive_words"] = [(str(names[i]), float(odds[i])) for i in top_pos]
    log("Top negative words: " + ", ".join(names[top_neg][:10]))
    log("Top positive words: " + ", ".join(names[top_pos][:10]))

    # ------------------------------------------------------------------ 6. references
    log("\n" + "=" * 72)
    log("5. CROSS-CHECK AND REFERENCE MODELS (same features, same split)")
    log("=" * 72)
    majority = int(np.bincount(y_tr).argmax())
    base_acc = float(np.mean(y_te == majority))
    log(f"Majority-class baseline accuracy: {base_acc:.4f}")
    results["baseline_acc"] = base_acc
    try:
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.linear_model import LogisticRegression
        Xtr, Xte = model._vectorise(X_tr_text), model._vectorise(X_te_text)
        sk = MultinomialNB(alpha=best_alpha).fit(Xtr, y_tr)
        max_diff = float(np.abs(sk.predict_proba(Xte) - model.model.predict_proba(Xte)).max())
        same = float(np.mean(sk.predict(Xte) == pred_te))
        log(f"scikit-learn MultinomialNB agreement with my implementation: {same:.4f} "
            f"(max |probability difference| = {max_diff:.2e})")
        lr = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, y_tr)
        m_lr = classification_metrics(y_te, lr.predict(Xte))
        log(f"Logistic Regression (reference): accuracy {m_lr['accuracy']:.4f}, macro-F1 {m_lr['macro_f1']:.4f}")
        results["sklearn_check"] = {"agreement": same, "max_prob_diff": max_diff}
        results["logreg"] = {"accuracy": m_lr["accuracy"], "macro_f1": m_lr["macro_f1"]}
    except ImportError:
        log("scikit-learn not installed: cross-check skipped.")

    # ------------------------------------------------------------------ 7. errors
    log("\n" + "=" * 72)
    log("6. ERROR ANALYSIS (test set)")
    log("=" * 72)
    wrong = pd.DataFrame({"review": X_te_text, "true": y_te, "predicted": pred_te,
                          "prob_positive": prob_te.round(3)})
    wrong = wrong[wrong["true"] != wrong["predicted"]]
    wrong.to_csv(C.TEST_ERRORS_PATH, index=False)
    log(f"{len(wrong)} of {len(y_te)} test reviews misclassified (saved to {C.TEST_ERRORS_PATH.name})")
    for _, r in wrong.head(5).iterrows():
        log(f"  true={C.LABEL_NAMES[r['true']]:<8} pred={C.LABEL_NAMES[r['predicted']]:<8} | {r['review'][:110]}")

    # accuracy for review sub-groups
    neg_re = re.compile(r"\b(not|no|never|nothing|n't|can't|won't|couldn't|wasn't|didn't)\b", re.I)
    has_neg = np.array([bool(neg_re.search(t)) for t in X_te_text])
    has_but = np.array([" but " in t.lower() for t in X_te_text])
    groups = {}
    for gname, mask in (("contains negation", has_neg), ("no negation", ~has_neg),
                        ("contains 'but' (mixed opinion)", has_but), ("no 'but'", ~has_but)):
        acc = float(np.mean(pred_te[mask] == y_te[mask])) if mask.any() else float("nan")
        groups[gname] = {"n": int(mask.sum()), "accuracy": acc}
        log(f"  accuracy, {gname:<32}: {acc:.3f}  (n={int(mask.sum())})")
    results["groups"] = groups

    # ---- learning curve
    curve = []
    for frac in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        n = int(len(X_tr_text) * frac)
        p = SentimentPipeline(chosen_cfg, alpha=best_alpha, ngram_range=chosen_ngram).fit(X_tr_text[:n], y_tr[:n])
        curve.append({"n_train": n, "test_acc": classification_metrics(y_te, p.predict(X_te_text))["accuracy"]})
    log("Learning curve (training size -> test accuracy): " +
        ", ".join(f"{c['n_train']}:{c['test_acc']:.3f}" for c in curve))
    results["learning_curve"] = curve

    # ------------------------------------------------------------------ 8. fresh
    log("\n" + "=" * 72)
    log("7. UNSEEN (FRESH) REVIEWS: LABELLING AND VALIDATION")
    log("=" * 72)
    labelled = label_fresh_reviews(model, fresh)
    labelled.to_csv(C.FRESH_LABELLED_PATH, index=False)
    make_callback_list(labelled).to_csv(C.CALLBACK_LIST_PATH, index=False)
    m_fresh, merged = validate_against_truth(labelled)
    log(f"Fresh reviews: {len(labelled)}; predicted negative (call-back list): "
        f"{int((labelled['predicted_label'] == 0).sum())}")
    k_fresh = int(round(m_fresh["accuracy"] * m_fresh["n"]))
    m_fresh["acc_ci"] = wilson_interval(k_fresh, m_fresh["n"])
    log(f"Accuracy {m_fresh['accuracy']:.4f} (95% CI {m_fresh['acc_ci'][0]:.3f}-{m_fresh['acc_ci'][1]:.3f}) | "
        f"macro-F1 {m_fresh['macro_f1']:.4f} | AUC {m_fresh['auc']:.4f}")
    for lab in (C.NEGATIVE, C.POSITIVE):
        pc = m_fresh["per_class"][lab]
        log(f"  {C.LABEL_NAMES[lab]:<9} precision {pc['precision']:.3f}  recall {pc['recall']:.3f}  "
            f"F1 {pc['f1']:.3f}  (n={pc['support']})")
    log(f"Confusion matrix [rows=true neg/pos, cols=pred neg/pos]: {m_fresh['confusion_matrix']}")
    results["fresh"] = m_fresh
    plot_confusion_matrix(m_fresh["confusion_matrix"], CLASS_NAMES, "Unseen fresh reviews",
                          C.FIGURE_DIR / "fig_cm_fresh.png")
    fresh_wrong = merged[~merged["correct"]]
    results["fresh_errors"] = [{"review": r["review"], "true": int(r["label"]),
                                "pred": int(r["predicted_label"]),
                                "prob_positive": float(r["prob_positive"])}
                               for _, r in fresh_wrong.iterrows()]
    log(f"Misclassified fresh reviews ({len(fresh_wrong)}):")
    for _, r in fresh_wrong.iterrows():
        log(f"  true={C.LABEL_NAMES[r['label']]:<8} pred={C.LABEL_NAMES[r['predicted_label']]:<8} "
            f"P(pos)={r['prob_positive']:.2f} | {r['review'][:100]}")

    # ------------------------------------------------------------------ save
    with open(C.RESULTS_JSON_PATH, "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    with open(C.OUTPUT_DIR / "training_log.txt", "w") as fh:
        fh.write("\n".join(LOG_LINES))
    log(f"\nSaved model, figures, predictions and results to {C.OUTPUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
