"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : src/data_generation.py
Purpose     : Build the labelled training dataset of restaurant reviews.

The project brief advises creating the dataset.  No internet access
was available while developing the project, so reviews are assembled from
sentence templates written in the style of real restaurant reviews.  To stop
the task from being trivially easy the generator deliberately adds:

  * negation          ("wasn't good", "can't complain", "not bad at all")
  * mixed opinions    ("lovely food but the service was awful"), where the
                        overall label follows the reviewer's final verdict
  * neutral filler    ("Came here on Saturday with friends.")
  * typos, casing and punctuation noise, emoticons
  * 2 % label noise   (reviews whose label is flipped, as happens with human
                        annotators)

Label convention: 1 = positive, 0 = negative.

Run it directly to (re)create data/restaurant_reviews.csv:
    python -m src.data_generation
"""

import random

import pandas as pd

from src.config import TRAIN_DATA_PATH, RANDOM_SEED, POSITIVE, NEGATIVE

# ---------------------------------------------------------------------------
# Vocabulary pools
# ---------------------------------------------------------------------------
DISHES = [
    "nasi lemak", "laksa", "satay", "roti canai", "char kuey teow", "fried chicken",
    "ramen", "sushi", "pizza", "pasta", "burger", "steak", "grilled salmon", "curry",
    "tom yum soup", "mee goreng", "caesar salad", "fish and chips", "dim sum",
    "cheesecake", "chocolate cake", "ice cream", "brunch platter", "lamb chops",
    "noodle soup", "teh tarik", "coffee", "tacos", "fried rice", "chicken rice",
]

POS_ADJ = [
    "delicious", "amazing", "fantastic", "excellent", "tasty", "fresh", "flavourful",
    "perfect", "wonderful", "superb", "great", "lovely", "outstanding", "mouthwatering",
    "juicy", "crispy", "tender", "divine", "scrumptious", "spot on", "heavenly",
]

NEG_ADJ = [
    "bland", "awful", "terrible", "cold", "overcooked", "greasy", "disgusting",
    "tasteless", "stale", "soggy", "dry", "burnt", "undercooked", "mediocre",
    "horrible", "rubbery", "watery", "salty", "inedible", "disappointing", "tough",
]

NEUTRAL_FILLER = [
    "Came here on Saturday with friends.", "We went for lunch.", "First time visiting this place.",
    "Visited with my family last weekend.", "Stopped by after work.", "We booked a table for four.",
    "It was a rainy evening.", "Went there for my birthday.", "The place is near the shopping mall.",
    "We ordered a few dishes to share.", "Sat outside near the entrance.", "Dropped in around noon.",
    "My colleague suggested this restaurant.", "We arrived at seven.", "Tried it after seeing photos online.",
]

# ---------------------------------------------------------------------------
# Sentence templates.  {d} = dish, {pa} = positive adjective, {na} = negative adjective
# ---------------------------------------------------------------------------
POS_SENTENCES = [
    "The {d} was {pa}.", "I really enjoyed the {d}.", "Loved the {d}, so {pa} and {pa2}.",
    "Best {d} I have had in a long time.", "The {d} here is {pa}!", "Their {d} never disappoints.",
    "My {d} came out hot and {pa}.", "Honestly the {d} was {pa}, I would order it again.",
    "The {d} was cooked perfectly.", "Such a {pa} {d}, worth every ringgit.",
    "Staff were friendly and attentive.", "Our waiter was polite and very helpful.",
    "Service was quick and efficient.", "The team went out of their way to look after us.",
    "The manager was kind and welcoming.", "Great atmosphere and a lovely view.",
    "The place was clean and cosy.", "Really good value for money.", "Portions were generous and prices fair.",
    "Food arrived fast and the staff were cheerful.", "Everything tasted fresh.",
    "Not bad at all.", "I can't complain about anything.", "Nothing to complain about here.",
    "There was no wait at all.", "I have never had a bad meal here.", "The {d} wasn't bad, actually quite {pa}.",
    "Couldn't fault the service.", "It wasn't crowded and the staff were lovely.", "No complaints from us.",
]

NEG_SENTENCES = [
    "The {d} was {na}.", "I couldn't finish my {d}, it was {na}.", "Worst {d} I have ever had.",
    "My {d} arrived {na} and I was disappointed.", "The {d} tasted {na}.", "The {d} was {na} and {na2}.",
    "Very {na} {d}, not worth the money.", "I was not happy with the {d}, it was {na}.",
    "The waiter was rude and ignored us.", "Service was painfully slow.", "We waited an hour for our food.",
    "Staff seemed uninterested and unhelpful.", "They got our order wrong twice.",
    "The manager was dismissive when we complained.", "The place was noisy and cramped.",
    "The table was dirty and sticky.", "Found a hair in my food.", "Way too expensive for what you get.",
    "Tiny portions and high prices.", "The toilets were filthy.",
    "The {d} wasn't good.", "Not worth the price.", "I would not recommend this place.",
    "Nothing special about the {d}.", "I didn't enjoy the {d} at all.", "The {d} was not fresh.",
    "There was no apology from the staff.", "Never had such bad service.", "The {d} wasn't hot and the staff didn't care.",
    "No flavour at all in the {d}.",
]

POS_CLOSINGS = [
    "Highly recommend!", "Will definitely come back.", "Five stars.", "A must visit.",
    "Can't wait to return.", "Great place overall.", "Would recommend to anyone.", "We left very happy.",
    "Definitely worth a visit.", "Thank you for a lovely evening.",
]

NEG_CLOSINGS = [
    "Avoid.", "Will not be returning.", "Total waste of money.", "Very disappointed.",
    "One star.", "Never again.", "Would not recommend.", "We left unhappy.",
    "Not coming back.", "Save your money and go elsewhere.",
]

# Mixed-opinion building blocks (aspect clauses without a final verdict)
POS_CLAUSES = [
    "the {d} was {pa}", "the staff were friendly", "the view was lovely", "the portions were generous",
    "the {d} was cooked well", "the decor was nice", "the prices were fair",
]
NEG_CLAUSES = [
    "the {d} was {na}", "the service was slow", "the waiter was rude", "it was far too noisy",
    "the {d} arrived cold", "the bill was too high", "the table was dirty",
]

EMOTICON_POS = [":)", ":D", "<3"]
EMOTICON_NEG = [":(", ":'("]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _fill(template: str, rng: random.Random) -> str:
    """
    Fill the placeholders of one sentence template with random vocabulary.

    Parameters
    ----------
    template : str
        Sentence containing {d}, {pa}, {pa2}, {na} or {na2} placeholders.
    rng : random.Random
        Random number generator (seeded, so output is reproducible).

    Returns
    -------
    str
        The completed sentence.
    """
    pa, pa2 = rng.sample(POS_ADJ, 2)
    na, na2 = rng.sample(NEG_ADJ, 2)
    return template.format(d=rng.choice(DISHES), pa=pa, pa2=pa2, na=na, na2=na2)


def _add_typos(text: str, rng: random.Random, rate: float = 0.03) -> str:
    """
    Randomly swap two neighbouring letters inside some words.

    Parameters
    ----------
    text : str
        Review text.
    rng : random.Random
        Random number generator.
    rate : float
        Probability that any single longer word receives a typo.

    Returns
    -------
    str
        Text with occasional typos such as "deliciuos".
    """
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) > 5 and w.isalpha() and rng.random() < rate:
            k = rng.randrange(1, len(w) - 2)
            words[i] = w[:k] + w[k + 1] + w[k] + w[k + 2:]
    return " ".join(words)


def _make_pure_review(positive: bool, rng: random.Random) -> str:
    """
    Build a review whose sentences all agree with its label.

    Parameters
    ----------
    positive : bool
        True for a positive review, False for a negative one.
    rng : random.Random
        Random number generator.

    Returns
    -------
    list of str
        One to three opinion sentences, optionally with a closing remark.
    """
    pool = POS_SENTENCES if positive else NEG_SENTENCES
    closings = POS_CLOSINGS if positive else NEG_CLOSINGS
    parts = [_fill(rng.choice(pool), rng) for _ in range(rng.randint(1, 3))]
    if rng.random() < 0.45:
        parts.append(rng.choice(closings))
    return parts


def _make_mixed_review(positive: bool, rng: random.Random) -> list:
    """
    Build a review that contains BOTH a positive and a negative remark.

    The overall label follows the reviewer's final verdict: the clause that
    comes after "but" decides the sentiment (a natural English pattern).

    Parameters
    ----------
    positive : bool
        True if the review ends positively, False if it ends negatively.
    rng : random.Random
        Random number generator.

    Returns
    -------
    list of str
        Sentences of the review.
    """
    good = _fill(rng.choice(POS_CLAUSES), rng)
    bad = _fill(rng.choice(NEG_CLAUSES), rng)
    if positive:       # minor complaint first, positive verdict last
        sentence = f"{bad.capitalize()} but {good}."
        closing = POS_CLOSINGS
    else:              # compliment first, negative verdict last
        sentence = f"{good.capitalize()} but {bad}."
        closing = NEG_CLOSINGS
    parts = [sentence]
    if rng.random() < 0.55:                        # many mixed reviews have no clear final verdict
        parts.append(rng.choice(closing))
    return parts


def _build_review(positive: bool, rng: random.Random) -> str:
    """
    Assemble one complete review, including filler and surface noise.

    Parameters
    ----------
    positive : bool
        Intended sentiment of the review.
    rng : random.Random
        Random number generator.

    Returns
    -------
    str
        A single review string.
    """
    parts = _make_mixed_review(positive, rng) if rng.random() < 0.18 else _make_pure_review(positive, rng)

    if rng.random() < 0.40:                        # neutral, non-opinion sentence
        parts.insert(rng.randint(0, len(parts)), rng.choice(NEUTRAL_FILLER))
    if rng.random() < 0.08:                        # emoticon at the end
        parts.append(rng.choice(EMOTICON_POS if positive else EMOTICON_NEG))

    text = " ".join(parts)
    text = _add_typos(text, rng)
    if rng.random() < 0.10:
        text = text.lower()
    if rng.random() < 0.06:
        text = text.replace(".", "!!!", 1)
    if rng.random() < 0.04:
        text = text.upper()
    return text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_dataset(n_positive: int = 1200, n_negative: int = 800,
                     seed: int = RANDOM_SEED, label_noise: float = 0.02) -> pd.DataFrame:
    """
    Generate a labelled, de-duplicated dataset of restaurant reviews.

    Exact duplicate reviews are removed so the same text can never appear in
    both the training and the test set (which would inflate accuracy).

    Parameters
    ----------
    n_positive, n_negative : int
        Number of reviews to create for each class (before label noise).
    seed : int
        Random seed.
    label_noise : float
        Fraction of reviews whose label is flipped to mimic annotation errors.

    Returns
    -------
    pandas.DataFrame
        Columns: review_id, review, label (1 = positive, 0 = negative).
    """
    rng = random.Random(seed)
    seen, rows = set(), []
    for positive, target in ((True, n_positive), (False, n_negative)):
        produced = 0
        while produced < target:
            text = _build_review(positive, rng)
            if text in seen:
                continue
            seen.add(text)
            rows.append((text, POSITIVE if positive else NEGATIVE))
            produced += 1

    rng.shuffle(rows)
    n_flip = int(round(label_noise * len(rows)))          # flip a small share of labels
    for idx in rng.sample(range(len(rows)), n_flip):
        text, label = rows[idx]
        rows[idx] = (text, 1 - label)

    df = pd.DataFrame(rows, columns=["review", "label"])
    df.insert(0, "review_id", range(1, len(df) + 1))
    return df


if __name__ == "__main__":
    data = generate_dataset()
    TRAIN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(TRAIN_DATA_PATH, index=False)
    print(f"Saved {len(data)} reviews to {TRAIN_DATA_PATH}")
    print(data["label"].value_counts().rename({1: "positive", 0: "negative"}))
    print(data.sample(8, random_state=1).to_string(index=False))
