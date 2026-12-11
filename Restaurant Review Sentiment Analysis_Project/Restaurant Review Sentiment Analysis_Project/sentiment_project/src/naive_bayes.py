"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : src/naive_bayes.py
Purpose     : From-scratch Multinomial Naive Bayes classifier.

Bayes' rule with the "naive" assumption that words are conditionally
independent given the class:

    P(class | review)  is proportional to  P(class) * product_w P(w | class)^count(w)

To avoid numerical underflow everything is computed with LOG probabilities:

    log P(class | review) = log P(class) + sum_w count(w) * log P(w | class)  (+ constant)

Word likelihoods use Laplace / Lidstone smoothing with parameter `alpha`:

    P(w | class) = (count(w, class) + alpha) / (total_words(class) + alpha * |V|)
"""

import numpy as np
from scipy import sparse


class MultinomialNaiveBayes:
    """
    Multinomial Naive Bayes for count features (Bag-of-Words).

    Parameters
    ----------
    alpha : float
        Additive smoothing.  alpha = 1 is classic Laplace smoothing; smaller
        values trust the training counts more, larger values flatten them.
    """

    def __init__(self, alpha: float = 1.0):
        """
        Create an untrained Multinomial Naive Bayes classifier.

        Parameters
        ----------
        alpha : float
            Smoothing constant added to every word count. It must be above 0
            so that log(0) never occurs.
        """
        
        if alpha <= 0:
            raise ValueError("alpha must be > 0 to avoid log(0).")
        self.alpha = alpha
        self.classes_ = None               # sorted array of class labels
        self.class_log_prior_ = None       # log P(class)
        self.feature_log_prob_ = None      # log P(word | class), shape (n_classes, n_features)

    # ------------------------------------------------------------------
    def fit(self, X, y) -> "MultinomialNaiveBayes":
        """
        Estimate priors and word likelihoods from the training data.

        Parameters
        ----------
        X : scipy.sparse matrix or ndarray, shape (n_reviews, n_features)
            Bag-of-Words count matrix of the training reviews.
        y : array-like, shape (n_reviews,)
            Class label of each training review (0 = negative, 1 = positive).

        Returns
        -------
        MultinomialNaiveBayes
            The fitted classifier.
        """
        X = sparse.csr_matrix(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes, n_features = len(self.classes_), X.shape[1]

        class_counts = np.zeros(n_classes)
        word_counts = np.zeros((n_classes, n_features))
        for i, c in enumerate(self.classes_):
            rows = X[y == c]
            class_counts[i] = rows.shape[0]
            word_counts[i] = np.asarray(rows.sum(axis=0)).ravel()   # total count of each word in class c

        # log P(class) from the class frequencies in the training set
        self.class_log_prior_ = np.log(class_counts / class_counts.sum())

        # Smoothed word likelihoods, then logged.
        smoothed = word_counts + self.alpha
        self.feature_log_prob_ = np.log(smoothed) - np.log(smoothed.sum(axis=1, keepdims=True))
        return self

    # ------------------------------------------------------------------
    def joint_log_likelihood(self, X) -> np.ndarray:
        """
        Compute log P(class) + sum_w count(w) * log P(w | class) for every review.

        Parameters
        ----------
        X : scipy.sparse matrix or ndarray, shape (n_reviews, n_features)
            Bag-of-Words counts.

        Returns
        -------
        ndarray, shape (n_reviews, n_classes)
            Un-normalised log posterior of each class.
        """
        X = sparse.csr_matrix(X)
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    # ------------------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        """
        Return the posterior probability of every class for every review.

        The log-sum-exp trick (subtract the row maximum) keeps the
        normalisation numerically stable.

        Parameters
        ----------
        X : scipy.sparse matrix or ndarray
            Bag-of-Words counts.

        Returns
        -------
        ndarray, shape (n_reviews, n_classes)
            Each row sums to 1; columns follow the order of `classes_`.
        """
        jll = self.joint_log_likelihood(X)
        jll = jll - jll.max(axis=1, keepdims=True)
        probs = np.exp(jll)
        return probs / probs.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------
    def predict(self, X) -> np.ndarray:
        """
        Predict the most probable class (MAP decision) for every review.

        Parameters
        ----------
        X : scipy.sparse matrix or ndarray
            Bag-of-Words counts.

        Returns
        -------
        ndarray, shape (n_reviews,)
            Predicted class labels.
        """
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]

    # ------------------------------------------------------------------
    def log_odds_per_word(self, positive_label=1, negative_label=0) -> np.ndarray:
        """
        Measure how strongly each word points towards the positive class.

        Parameters
        ----------
        positive_label, negative_label : int
            Which entries of `classes_` are the positive / negative classes.

        Returns
        -------
        ndarray, shape (n_features,)
            log P(w | positive) - log P(w | negative).  Large positive values
            mean "strong positive word", large negative values mean "strong
            negative word".
        """
        pos = int(np.where(self.classes_ == positive_label)[0][0])
        neg = int(np.where(self.classes_ == negative_label)[0][0])
        return self.feature_log_prob_[pos] - self.feature_log_prob_[neg]
