"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : src/preprocessing.py
Purpose     : Text-cleaning pipeline for restaurant reviews.

Pipeline (each step can be switched on/off through PreprocessConfig so the
effect of every step can be measured in the ablation study):

    raw review
      -> 1. normalise      (lower-case, strip HTML/URLs, map emoticons,
                            expand contractions, squeeze elongated words)
      -> 2. tokenise       (words + sentence punctuation markers)
      -> 3. negation mark  (not good  ->  not NOT_good)
      -> 4. stop-word removal (negation words are deliberately KEPT)
      -> 5. light stemming (tasty -> tast, dishes -> dish, ...)
      -> list of tokens ready for the Bag-of-Words model
"""

import re
from dataclasses import dataclass, asdict
from typing import List

# ---------------------------------------------------------------------------
# Static resources
# ---------------------------------------------------------------------------

# Words that flip the polarity of the words that follow them.
NEGATION_WORDS = {
    "not", "no", "never", "nothing", "nobody", "none", "neither", "nor",
    "without", "hardly", "barely", "cannot",
}

# Stop-word list.  It is hand-built (no internet / NLTK download required) and
# it intentionally EXCLUDES negations and a few intensifiers ("too", "very",
# "really", "so") because removing them destroys sentiment information, e.g.
# "not good" would become "good" and be classified as positive.
STOP_WORDS = {
    "a", "an", "the", "and", "or", "if", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on",
    "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "own", "same", "than",
    "can", "will", "just", "should", "now", "i", "me", "my", "myself", "we",
    "our", "ours", "you", "your", "yours", "he", "him", "his", "she", "her",
    "it", "its", "they", "them", "their", "what", "which", "who", "whom",
    "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "would", "could", "as", "until", "while", "because",
    "s", "t", "d", "ll", "m", "o", "re", "ve", "y", "us", "also", "get",
    "got", "went", "came", "come", "go",
}

# Emoticons / emoji mapped to two sentiment tokens (they carry real signal).
POSITIVE_EMOTICONS = [":)", ":-)", ":d", ":-d", "<3", "^_^", "\U0001F60A",
                      "\U0001F600", "\U0001F60D", "\U0001F44D", "\u2764"]
NEGATIVE_EMOTICONS = [":(", ":-(", ":'(", ">:(", "\U0001F621", "\U0001F61E",
                      "\U0001F44E", "\U0001F92E"]

# Regular expressions are compiled once for speed.
_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_ELONGATION_RE = re.compile(r"(.)\1{2,}")                   # sooooo -> soo
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[.!?,;:]")      # words OR sentence punctuation
_PUNCT_TOKENS = {".", "!", "?", ",", ";", ":"}

# Words the stemmer must not touch (they look like "-ing" verbs but are not).
_PROTECTED_WORDS = {"anything", "nothing", "something", "everything", "thing",
                    "evening", "morning", "king", "wing", "wings", "ring"}

# Contractions that are not covered by the generic "n't" rule.
_SPECIAL_CONTRACTIONS = {
    "can't": "can not", "won't": "will not", "shan't": "shall not",
    "cannot": "can not", "ain't": "is not",
}


# ---------------------------------------------------------------------------
# Configuration object
# ---------------------------------------------------------------------------
@dataclass
class PreprocessConfig:
    """
    Switches that control which cleaning steps are applied.

    remove_stopwords : drop common function words (negations are kept)
    stem             : apply the light suffix-stripping stemmer
    mark_negation    : prefix words inside a negation scope with "NOT_"
    negation_window  : how many content words after a negation are marked
    """
    remove_stopwords: bool = True
    stem: bool = True
    mark_negation: bool = True
    negation_window: int = 3

    def as_dict(self) -> dict:
        """Return the configuration as a plain dictionary (for logging/JSON)."""
        return asdict(self)

    def short_name(self) -> str:
        """Return a compact human-readable label such as 'stop+stem+neg'."""
        parts = ["clean"]
        if self.remove_stopwords:
            parts.append("stop")
        if self.stem:
            parts.append("stem")
        if self.mark_negation:
            parts.append("neg")
        return "+".join(parts)


# ---------------------------------------------------------------------------
# Step 1 - normalisation
# ---------------------------------------------------------------------------
def normalise_text(text: str) -> str:
    """
    Convert a raw review into a clean lower-case string.

    Parameters
    ----------
    text : str
        The raw review exactly as written by the customer.

    Returns
    -------
    str
        Lower-cased text with HTML tags and URLs removed, emoticons replaced
        by sentiment tokens, contractions expanded and digits removed.
    """
    if not isinstance(text, str):          # guard against NaN / None rows
        return ""

    text = text.lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)

    # Replace emoticons BEFORE punctuation is stripped, otherwise ":)" is lost.
    # The surrounding full stops end any open negation scope, so that
    # "not rude :)" does not turn the smiley into "NOT_happyface".
    for emo in POSITIVE_EMOTICONS:
        text = text.replace(emo, " . happyface . ")
    for emo in NEGATIVE_EMOTICONS:
        text = text.replace(emo, " . sadface . ")

    # Typographic apostrophes -> plain apostrophe so contraction rules match.
    text = text.replace("\u2019", "'").replace("\u2018", "'")

    # Expand contractions: "wasn't" -> "was not", "can't" -> "can not".
    for short, long_form in _SPECIAL_CONTRACTIONS.items():
        text = text.replace(short, long_form)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'(s|m|re|ve|ll|d)\b", "", text)   # drop remaining clitics

    text = _ELONGATION_RE.sub(r"\1\1", text)           # "sooo good" -> "soo good"
    text = re.sub(r"\d+", " ", text)                    # numbers add little value
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Step 2 - tokenisation
# ---------------------------------------------------------------------------
def tokenise(text: str) -> List[str]:
    """
    Split normalised text into word tokens and sentence-punctuation tokens.

    Punctuation tokens (. ! ? , ; :) are kept at this stage because they mark
    the end of a negation scope; they are removed later.

    Parameters
    ----------
    text : str
        Output of normalise_text().

    Returns
    -------
    list of str
        Tokens in their original order.
    """
    return _TOKEN_RE.findall(text)


# ---------------------------------------------------------------------------
# Step 3 - negation marking
# ---------------------------------------------------------------------------
def mark_negation(tokens: List[str], window: int = 3) -> List[str]:
    """
    Prefix the content words that follow a negation with "NOT_".

    Example: ["food", "was", "not", "very", "good", "."]
          -> ["food", "was", "not", "NOT_very", "NOT_good", "."]

    The scope ends after `window` content words, at punctuation, or at the
    contrast word "but" (whichever comes first).  Stop-words inside the scope
    are skipped, they are not marked and do not use up the window.

    Parameters
    ----------
    tokens : list of str
        Output of tokenise().
    window : int
        Maximum number of content words affected by one negation.

    Returns
    -------
    list of str
        New token list with negated words prefixed by "NOT_".
    """
    marked = []
    in_scope = False
    words_marked = 0

    for tok in tokens:
        if tok in _PUNCT_TOKENS or tok == "but":
            in_scope = False                     # scope ends at punctuation / "but"
            marked.append(tok)
        elif tok in NEGATION_WORDS:
            in_scope = True                      # a new negation opens a new scope
            words_marked = 0
            marked.append(tok)
        elif in_scope and tok not in STOP_WORDS:
            marked.append("NOT_" + tok)
            words_marked += 1
            if words_marked >= window:
                in_scope = False
        else:
            marked.append(tok)
    return marked


# ---------------------------------------------------------------------------
# Step 5 - stemming
# ---------------------------------------------------------------------------
def light_stem(word: str) -> str:
    """
    Strip a small set of common English suffixes (a light stemmer).

    It is intentionally conservative: very short words are left alone so that
    sentiment words such as "bad", "dry" or "bland" are not damaged.  A
    "NOT_" prefix is preserved.

    Parameters
    ----------
    word : str
        A single token, possibly starting with "NOT_".

    Returns
    -------
    str
        The stemmed token.
    """
    prefix = ""
    if word.startswith("NOT_"):
        prefix, word = "NOT_", word[4:]

    # Words that end in "-thing" / "-ing" but are not verbs: leave untouched.
    if word in _PROTECTED_WORDS:
        return prefix + word

    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"                         # berries -> berry
    elif len(word) > 4 and word.endswith("sses"):
        word = word[:-2]                               # dresses -> dress
    elif len(word) > 5 and word.endswith("ing"):
        word = word[:-3]                               # cooking -> cook
        if len(word) > 2 and word[-1] == word[-2]:     # running -> runn -> run
            word = word[:-1]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]                               # disappointed -> disappoint
        if len(word) > 2 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 5 and word.endswith("ly"):
        word = word[:-2]                               # quickly -> quick
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]                               # dishes -> dishe

    return prefix + word


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def preprocess(text: str, config: PreprocessConfig = None) -> List[str]:
    """
    Run the complete cleaning pipeline on ONE review.

    Parameters
    ----------
    text : str
        Raw review text.
    config : PreprocessConfig, optional
        Which steps to apply.  Defaults to all steps switched on.

    Returns
    -------
    list of str
        Final tokens (no punctuation) that are fed to the Bag-of-Words model.
    """
    config = config or PreprocessConfig()

    tokens = tokenise(normalise_text(text))

    if config.mark_negation:
        tokens = mark_negation(tokens, config.negation_window)

    # Punctuation has done its job (negation scope), so remove it now.
    tokens = [t for t in tokens if t not in _PUNCT_TOKENS]

    if config.remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]

    if config.stem:
        tokens = [light_stem(t) for t in tokens]

    # Drop one-letter leftovers (e.g. stray "x") that carry no meaning.
    return [t for t in tokens if len(t.replace("NOT_", "")) > 1]


def preprocess_many(texts, config: PreprocessConfig = None) -> List[List[str]]:
    """
    Apply preprocess() to a whole collection of reviews.

    Parameters
    ----------
    texts : iterable of str
        Raw reviews.
    config : PreprocessConfig, optional
        Which steps to apply.

    Returns
    -------
    list of list of str
        One token list per review, in the same order as the input.
    """
    return [preprocess(t, config) for t in texts]
