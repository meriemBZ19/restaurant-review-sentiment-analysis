"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : src/pipeline.py
Purpose     : Glue class that chains  preprocessing -> Bag-of-Words -> Naive
              Bayes  into a single object with fit / predict methods.  Having
              one object makes cross-validation, saving the model and the live
              demo much simpler.
"""

import pickle
from pathlib import Path

import numpy as np

from src.bag_of_words import BagOfWords
from src.naive_bayes import MultinomialNaiveBayes
from src.preprocessing import PreprocessConfig, preprocess_many, preprocess
from src.config import NEGATIVE, POSITIVE


class SentimentPipeline:
    """
    End-to-end binary sentiment classifier for restaurant reviews.

    Parameters
    ----------
    prep_config : PreprocessConfig
        Cleaning steps to apply (see preprocessing.py).
    alpha : float
        Naive Bayes smoothing parameter.
    min_df : int
        Minimum document frequency for a term to enter the vocabulary.
    ngram_range : tuple
        (1, 1) for unigrams, (1, 2) for unigrams + bigrams.
    binary : bool
        Use presence/absence instead of counts in the Bag-of-Words.
    """

    def __init__(self, prep_config: PreprocessConfig = None, alpha: float = 1.0,
                 min_df: int = 2, ngram_range=(1, 1), binary: bool = False):
        
        """
        Create the full pipeline: preprocessing, Bag-of-Words and Naive Bayes.

        Parameters
        ----------
        prep_config : PreprocessConfig or None
            Which cleaning steps to apply. None uses the default settings.
        alpha : float
            Smoothing constant passed to the Naive Bayes classifier.
        min_df : int
            Minimum review frequency for a term, passed to Bag-of-Words.
        ngram_range : tuple of int
            Word-group sizes, passed to Bag-of-Words.
        binary : bool
            Whether Bag-of-Words records presence instead of counts.
        """
        
        self.prep_config = prep_config or PreprocessConfig()
        self.alpha = alpha
        self.min_df = min_df
        self.ngram_range = ngram_range
        self.binary = binary
        self.bow = BagOfWords(min_df=min_df, ngram_range=ngram_range, binary=binary)
        self.model = MultinomialNaiveBayes(alpha=alpha)

    # ------------------------------------------------------------------
    def fit(self, texts, labels) -> "SentimentPipeline":
        """
        Learn the vocabulary and the Naive Bayes parameters.

        Parameters
        ----------
        texts : iterable of str
            Raw training reviews.
        labels : array-like of int
            0 = negative, 1 = positive.

        Returns
        -------
        SentimentPipeline
            The fitted pipeline.
        """
        tokens = preprocess_many(texts, self.prep_config)
        X = self.bow.fit_transform(tokens)
        self.model.fit(X, labels)
        return self

    # ------------------------------------------------------------------
    def _vectorise(self, texts):
        """
        Clean raw reviews and turn them into a Bag-of-Words count matrix.

        Parameters
        ----------
        texts : iterable of str
            Raw reviews.

        Returns
        -------
        scipy.sparse.csr_matrix
            Document-term matrix using the vocabulary learned in fit().
        """
        return self.bow.transform(preprocess_many(texts, self.prep_config))

    # ------------------------------------------------------------------
    def predict(self, texts) -> np.ndarray:
        """
        Predict 0 (negative) or 1 (positive) for every review.

        Parameters
        ----------
        texts : iterable of str
            Raw reviews.

        Returns
        -------
        ndarray of int
            Predicted labels.
        """
        return self.model.predict(self._vectorise(texts))

    # ------------------------------------------------------------------
    def predict_proba_positive(self, texts) -> np.ndarray:
        """
        Probability that each review is positive.

        Parameters
        ----------
        texts : iterable of str
            Raw reviews.

        Returns
        -------
        ndarray of float
            P(positive | review) for every review.
        """
        probs = self.model.predict_proba(self._vectorise(texts))
        pos_col = int(np.where(self.model.classes_ == POSITIVE)[0][0])
        return probs[:, pos_col]

    # ------------------------------------------------------------------
    def explain(self, text: str, top_n: int = 5):
        """
        List the words that pushed a single review towards each class.

        The contribution of a word is count * (log P(w|pos) - log P(w|neg)).

        Parameters
        ----------
        text : str
            One raw review.
        top_n : int
            How many words to return for each direction.

        Returns
        -------
        (list, list)
            Top positive (word, score) pairs and top negative (word, score)
            pairs found in the review.
        """
        tokens = preprocess(text, self.prep_config)
        X = self.bow.transform([tokens]).toarray().ravel()
        contrib = X * self.model.log_odds_per_word(POSITIVE, NEGATIVE)
        names = self.bow.feature_names_
        present = [(names[i], float(contrib[i])) for i in np.nonzero(X)[0]]
        pos = sorted([p for p in present if p[1] > 0], key=lambda p: -p[1])[:top_n]
        neg = sorted([p for p in present if p[1] < 0], key=lambda p: p[1])[:top_n]
        return pos, neg

    # ------------------------------------------------------------------
    def save(self, path) -> None:
        """
        Serialise the fitted pipeline to disk with pickle.

        Parameters
        ----------
        path : str or Path
            Destination file.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    # ------------------------------------------------------------------
    @staticmethod
    def load(path) -> "SentimentPipeline":
        """
        Load a pipeline previously stored with save().

        Parameters
        ----------
        path : str or Path
            File written by save().

        Returns
        -------
        SentimentPipeline
            The restored, ready-to-use pipeline.
        """
        with open(path, "rb") as fh:
            return pickle.load(fh)
