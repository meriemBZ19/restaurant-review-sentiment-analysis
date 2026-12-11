"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : src/bag_of_words.py
Purpose     : From-scratch Bag-of-Words (BoW) vectoriser.

A BoW model ignores word order and represents every review as a vector of
word counts over a fixed vocabulary learned from the TRAINING reviews only.
Words that were never seen in training are silently ignored at prediction
time (the standard behaviour, and the reason unseen vocabulary hurts BoW).
"""

from collections import Counter
from typing import Dict, List

import numpy as np
from scipy import sparse


class BagOfWords:
  
    
    
    
    def __init__(self, min_df: int = 2, ngram_range=(1, 1), binary: bool = False):
        """
            A count vectoriser Bag-of-Words model tailored for working with pre-split reviews.
        
            Parameters
            ----------
            min_df : integer
               Includes only those features that are present in at least min_df different reviews.
               Infrequent features (such as typos, single-word items) add unnecessary dimensions to the feature space with little information.
            ngram_range : tuple (min_n, max_n)
               Represents n-grams from min_n to max_n. For example, (1, 1) stands for unigrams, and (1, 2) for unigrams and bigrams.
            binary : boolean
               If true, the feature is present in a document no more than once (presence/absence).
            """
    
        self.min_df = min_df
        self.ngram_range = ngram_range
        self.binary = binary
        self.vocabulary_: Dict[str, int] = {}     # term -> column index
        self.feature_names_: List[str] = []       # column index -> term

    # ------------------------------------------------------------------
    def _make_terms(self, tokens: List[str]) -> List[str]:
        """
        Turn one review's tokens into the list of terms (n-grams) to be counted.

        Parameters
        ----------
        tokens : list of str
            Pre-processed tokens of a single review.

        Returns
        -------
        list of str
            Unigrams and, if requested, bigrams joined with an underscore.
        """
        low, high = self.ngram_range
        terms = []
        for n in range(low, high + 1):
            for i in range(len(tokens) - n + 1):
                terms.append("_".join(tokens[i:i + n]))
        return terms

    # ------------------------------------------------------------------
    def fit(self, token_lists: List[List[str]]) -> "BagOfWords":
        """
        Learn the vocabulary from the training reviews.

        Parameters
        ----------
        token_lists : list of list of str
            Pre-processed training reviews.

        Returns
        -------
        BagOfWords
            The fitted object (so calls can be chained).
        """
        doc_freq = Counter()
        for tokens in token_lists:
            doc_freq.update(set(self._make_terms(tokens)))   # count each term once per review

        kept = sorted(t for t, df in doc_freq.items() if df >= self.min_df)
        self.vocabulary_ = {term: idx for idx, term in enumerate(kept)}
        self.feature_names_ = kept
        return self

    # ------------------------------------------------------------------
    def transform(self, token_lists: List[List[str]]) -> sparse.csr_matrix:
        """
        Convert reviews into a sparse document-term count matrix.

        Parameters
        ----------
        token_lists : list of list of str
            Pre-processed reviews (training, test or fresh).

        Returns
        -------
        scipy.sparse.csr_matrix, shape (n_reviews, vocabulary_size)
            Entry [i, j] is how often term j occurs in review i.
        """
        rows, cols, vals = [], [], []
        for row_idx, tokens in enumerate(token_lists):
            counts = Counter(self._make_terms(tokens))
            for term, count in counts.items():
                col_idx = self.vocabulary_.get(term)
                if col_idx is not None:                      # ignore out-of-vocabulary terms
                    rows.append(row_idx)
                    cols.append(col_idx)
                    vals.append(1 if self.binary else count)

        shape = (len(token_lists), len(self.vocabulary_))
        return sparse.csr_matrix((vals, (rows, cols)), shape=shape, dtype=np.float64)

    # ------------------------------------------------------------------
    def fit_transform(self, token_lists: List[List[str]]) -> sparse.csr_matrix:
        """
        Learn the vocabulary and transform the same reviews in one call.

        Parameters
        ----------
        token_lists : list of list of str
            Pre-processed training reviews.

        Returns
        -------
        scipy.sparse.csr_matrix
            Document-term count matrix of the training reviews.
        """
        return self.fit(token_lists).transform(token_lists)
