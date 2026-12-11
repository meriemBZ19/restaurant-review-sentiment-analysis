"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : tests/test_project.py
Purpose     : Unit tests for the main building blocks.
Run with    : python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

from src.bag_of_words import BagOfWords
from src.evaluation import (classification_metrics, confusion_matrix, roc_auc_score,
                            stratified_kfold, stratified_split, wilson_interval)
from src.naive_bayes import MultinomialNaiveBayes
from src.pipeline import SentimentPipeline
from src.preprocessing import PreprocessConfig, mark_negation, normalise_text, preprocess


class TestPreprocessing(unittest.TestCase):
    """Checks for the text-cleaning steps."""

    def test_contractions_and_case(self):
        """'Wasn't' must become 'was not' in lower case."""
        self.assertEqual(normalise_text("It WASN'T good"), "it was not good")

    def test_negation_is_kept_and_marked(self):
        """Stop-word removal must keep 'not' and mark the next word."""
        self.assertEqual(preprocess("The food was not good."), ["food", "not", "NOT_good"])

    def test_negation_scope_ends_at_punctuation(self):
        """Words after a full stop are outside the negation scope."""
        self.assertEqual(mark_negation(["not", "good", ".", "tasty"]), ["not", "NOT_good", ".", "tasty"])

    def test_emoticon_becomes_token(self):
        """A smiley is converted to a sentiment token instead of being deleted."""
        self.assertIn("happyface", preprocess("Great :)", PreprocessConfig(False, False, False)))

    def test_urls_and_html_removed(self):
        """HTML tags and URLs carry no sentiment and must disappear."""
        self.assertEqual(preprocess("<b>Great</b> http://x.com pizza"), ["great", "pizza"])


class TestBagOfWordsAndNB(unittest.TestCase):
    """Checks for the vectoriser and the Naive Bayes classifier."""

    def test_bow_counts(self):
        """Counts must match a hand calculation; rare words are pruned by min_df."""
        bow = BagOfWords(min_df=1).fit([["good", "good", "food"], ["bad", "food"]])
        X = bow.transform([["good", "good", "food", "unknown"]]).toarray()[0]
        self.assertEqual(dict(zip(bow.feature_names_, X)), {"bad": 0, "food": 1, "good": 2})

    def test_nb_probabilities_sum_to_one(self):
        """Posterior probabilities of both classes must sum to 1."""
        X = np.array([[3, 0], [2, 1], [0, 3], [1, 2]])
        nb = MultinomialNaiveBayes(alpha=1).fit(X, [1, 1, 0, 0])
        self.assertTrue(np.allclose(nb.predict_proba(X).sum(axis=1), 1.0))

    def test_nb_learns_simple_rule(self):
        """A word that only appears in positive reviews must push towards positive."""
        X = np.array([[3, 0], [2, 0], [0, 3], [0, 2]])
        nb = MultinomialNaiveBayes().fit(X, [1, 1, 0, 0])
        self.assertEqual(list(nb.predict(np.array([[1, 0], [0, 1]]))), [1, 0])

    def test_nb_matches_sklearn(self):
        """My implementation must reproduce scikit-learn's MultinomialNB exactly."""
        try:
            from sklearn.naive_bayes import MultinomialNB
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(0)
        X, y = rng.integers(0, 4, size=(60, 15)), rng.integers(0, 2, size=60)
        mine = MultinomialNaiveBayes(alpha=0.5).fit(X, y)
        ref = MultinomialNB(alpha=0.5).fit(X, y)
        self.assertTrue(np.allclose(mine.predict_proba(X), ref.predict_proba(X)))

    def test_pipeline_end_to_end(self):
        """A tiny pipeline must separate obviously positive and negative reviews."""
        texts = ["great tasty food", "lovely friendly staff", "terrible cold food", "rude awful staff"] * 3
        labels = [1, 1, 0, 0] * 3
        pipe = SentimentPipeline(min_df=1).fit(texts, labels)
        self.assertEqual(list(pipe.predict(["great lovely food", "awful terrible staff"])), [1, 0])


class TestEvaluation(unittest.TestCase):
    """Checks for the metrics and data-splitting helpers."""

    def test_metrics_hand_example(self):
        """Accuracy / precision / recall must match a hand calculation."""
        y_true, y_pred = [1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1]
        self.assertEqual(confusion_matrix(y_true, y_pred).tolist(), [[2, 1], [1, 2]])
        m = classification_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertAlmostEqual(m["per_class"][1]["precision"], 2 / 3)

    def test_auc_perfect_and_random(self):
        """AUC must be 1 for perfectly separated scores and 0.5 for identical scores."""
        self.assertEqual(roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(roc_auc_score([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_split_is_disjoint_and_stratified(self):
        """Train and test indices must not overlap and keep the class ratio."""
        y = np.array([0] * 40 + [1] * 60)
        tr, te = stratified_split(y, 0.2, seed=1)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(int(y[te].sum()), 12)

    def test_wilson_interval_contains_estimate(self):
        """The interval must bracket the observed accuracy and stay inside [0, 1]."""
        lo, hi = wilson_interval(56, 60)
        self.assertTrue(0.0 <= lo < 56 / 60 < hi <= 1.0)

    def test_kfold_covers_every_item_once(self):
        """Every review must appear in exactly one validation fold."""
        y = np.array([0, 1] * 25)
        seen = np.concatenate([va for _, va in stratified_kfold(y, 5, seed=1)])
        self.assertEqual(sorted(seen.tolist()), list(range(50)))


if __name__ == "__main__":
    unittest.main()
