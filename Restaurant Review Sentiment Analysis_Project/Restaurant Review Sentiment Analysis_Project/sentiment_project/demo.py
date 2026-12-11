"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : demo.py
Purpose     : Live demonstration.  Type a restaurant review and the trained
              model says whether it is positive or negative, how confident it
              is, which words drove the decision and whether the customer
              should be called back.

Usage:
    python demo.py              # interactive prompt (type 'quit' to leave)
    python demo.py --examples   # run a few built-in reviews, no typing needed
"""

import argparse

from src.config import MODEL_PATH
from src.pipeline import SentimentPipeline

EXAMPLE_REVIEWS = [
    "The laksa was fantastic and the staff were so friendly. Will definitely come back!",
    "We waited an hour, the food was cold and the waiter was rude. Never again.",
    "Not bad at all, I can't complain about the service.",
    "The steak was good but the place was filthy and noisy.",
]


def show_prediction(model: SentimentPipeline, review: str) -> None:
    """
    Print the model's decision for ONE review in a readable block.

    Parameters
    ----------
    model : SentimentPipeline
        The fitted classifier.
    review : str
        Review text typed (or supplied) by the user.
    """
    p_pos = float(model.predict_proba_positive([review])[0])
    label = "POSITIVE" if p_pos >= 0.5 else "NEGATIVE"
    confidence = p_pos if p_pos >= 0.5 else 1 - p_pos
    pos_words, neg_words = model.explain(review, top_n=4)

    print(f"\nReview    : {review}")
    print(f"Sentiment : {label}   (confidence {confidence:.1%})")
    if pos_words:
        print("Positive cues: " + ", ".join(f"{w} ({s:+.1f})" for w, s in pos_words))
    if neg_words:
        print("Negative cues: " + ", ".join(f"{w} ({s:+.1f})" for w, s in neg_words))
    if label == "NEGATIVE":
        print("Action    : ADD TO CALL-BACK LIST for the customer-support team.")
    else:
        print("Action    : No call-back needed.")


def main() -> None:
    """Load the saved model and run either the built-in examples or an interactive loop."""
    parser = argparse.ArgumentParser(description="Restaurant review sentiment demo")
    parser.add_argument("--examples", action="store_true", help="run built-in example reviews")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run:  python train.py  first.")
    model = SentimentPipeline.load(MODEL_PATH)

    if args.examples:
        for review in EXAMPLE_REVIEWS:
            show_prediction(model, review)
        return

    print("Restaurant review sentiment classifier. Type a review, or 'quit' to exit.")
    while True:
        review = input("\nReview> ").strip()
        if review.lower() in {"quit", "exit", "q"}:
            break
        if review:
            show_prediction(model, review)


if __name__ == "__main__":
    main()
