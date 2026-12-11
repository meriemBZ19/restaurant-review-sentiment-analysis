"""
Name        : Meriem Boudebza
Student ID  : SCSJ2400312
Module      : 6COM2000 Advanced Artificial Intelligence (Project)
File        : src/fresh_reviews.py
Purpose     : Build the "fresh customer reviews" that the restaurant wants
              labelled (the unseen / validation data set).

The 60 reviews below were written in different wording from the
template generator used for training, to imitate real reviews that arrive
after the model has been built.  They include hard cases: negation inside a
positive review ("not oily at all"), low expectations that were beaten,
mixed opinions and criticism that is expressed indirectly.

The correct labels were assigned and are stored in a SEPARATE
file (fresh_reviews_truth.csv).  The model never sees that file while
predicting; it is only used afterwards to measure how well the unseen
reviews were labelled.

Run directly to (re)create both CSV files:
    python -m src.fresh_reviews
"""

import random

import pandas as pd

from src.config import FRESH_REVIEWS_PATH, FRESH_TRUTH_PATH, POSITIVE, NEGATIVE

P, N = POSITIVE, NEGATIVE

# (review text, true label)
FRESH_REVIEWS = [
    # ----------------------------- positive ------------------------------
    ("Absolutely loved the laksa here, rich broth and generous prawns. Staff were lovely too.", P),
    ("Best nasi lemak I've had in Johor Bahru. The sambal has real kick and the chicken was crispy. Will be back!", P),
    ("Great place for a family dinner. The kids menu was sensible and the waiter was very patient with us.", P),
    ("Cosy little spot with fantastic coffee. The cheesecake was heavenly.", P),
    ("Service was quick, food was hot and everything tasted fresh. Nothing to complain about.", P),
    ("We celebrated my mum's birthday here and the team brought out a surprise cake. So thoughtful, thank you!", P),
    ("The steak was cooked exactly how I asked for it, medium rare and juicy. Worth every ringgit.", P),
    ("Pleasantly surprised. I expected an average tourist trap but the satay was smoky and tender.", P),
    ("Not the cheapest place, but the portions are huge and the quality shows. I left full and happy.", P),
    ("Friendly owner, clean tables, and a menu with plenty of vegetarian choices. Happy to recommend.", P),
    ("The roti canai was fluffy and the dhal curry had so much flavour. Cheap and cheerful!", P),
    ("Lovely view of the sea at sunset, and the grilled fish was spot on.", P),
    ("I don't usually write reviews but this place deserves one. Brilliant food, brilliant staff.", P),
    ("Quick lunch spot near the office. Fast service, tasty noodles, fair price. I'm a regular now.", P),
    ("Their sushi platter is fresh and beautifully presented. Honestly can't fault it.", P),
    ("Reservations were handled smoothly and we were seated straight away. The tom yum soup was fiery and delicious.", P),
    ("Stopped by after a long drive and the staff made us feel really welcome. The fried chicken was crunchy and not oily at all.", P),
    ("Good vibes, great music, amazing cocktails. We stayed way longer than planned.", P),
    ("My go-to place for weekend brunch. The eggs benedict never disappoints.", P),
    ("Wasn't expecting much from a small cafe but wow, the pasta was outstanding.", P),
    ("The dessert menu is a treat. Try the chocolate lava cake, you won't regret it.", P),
    ("Super impressed with how the manager dealt with our allergy requests. Felt safe and looked after.", P),
    ("Authentic flavours, reasonable prices and a warm welcome. Five stars from us.", P),
    ("The ramen broth was deep and comforting and the noodles had perfect bite. Already planning my next visit.", P),
    ("Clean, bright and very efficient. The set lunch is excellent value.", P),
    ("Delicious food and zero waiting time even on a busy Friday night. Impressive.", P),
    ("The char kuey teow had proper wok hei. Better than most places in town.", P),
    ("Staff remembered our order from last time. That kind of attention is rare these days.", P),
    ("Honestly one of the best meals I've had this year. The lamb was melt-in-the-mouth.", P),
    ("Loved it! The kids devoured their burgers and my curry was spot on.", P),
    ("Fresh ingredients and generous portions. I can see why it is always full.", P),
    ("Would happily go back. The teh tarik was frothy and the mee goreng was full of flavour.", P),
    ("A hidden gem. Don't let the plain exterior fool you, the food inside is superb.", P),
    ("Prompt service and a really tasty set of dishes for sharing. We were very satisfied.", P),
    # ----------------------------- negative ------------------------------
    ("Waited almost an hour for two bowls of noodles. When they finally came they were lukewarm. Never again.", N),
    ("The chicken was dry and the rice was hard. For these prices I expected much better.", N),
    ("Rude waiter who rolled his eyes when we asked for the bill. Will not be returning.", N),
    ("Found a hair in my soup and the staff just shrugged. Disgusting.", N),
    ("Overpriced and underwhelming. The portions were tiny and the sauce tasted like it came out of a packet.", N),
    ("Tables were sticky and the toilet was filthy. Not a place I'd bring my family.", N),
    ("They forgot half of our order and then charged us for everything. Terrible experience.", N),
    ("The steak was tough as leather, I asked for medium and got well done. Very disappointed.", N),
    ("Noisy, cramped and the air con was broken. I could barely finish my meal.", N),
    ("Bland curry, stale bread and a manager who didn't seem to care. Avoid.", N),
    ("I really wanted to like this place, but the food was greasy and the service was slow.", N),
    ("Not worth the hype. The laksa was watery and the prawns were not fresh.", N),
    ("Waste of money. My burger arrived cold and the fries were soggy.", N),
    ("Ordered takeaway and it took 90 minutes. Food was cold and half the items were missing.", N),
    ("The cocktail tasted like cheap syrup and the music was far too loud to talk. Left early.", N),
    ("Food poisoning the next day. I'm never eating here again.", N),
    ("Service was a joke. We had to ask three times for water.", N),
    ("The pasta was overcooked and swimming in oil. I couldn't finish it.", N),
    ("I'm sorry to say it was a letdown. Everything tasted reheated and the staff were indifferent.", N),
    ("Prices have gone up but quality has gone down. Disappointing.", N),
    ("Dirty cutlery, stale rice and no apology from the staff. Awful.", N),
    ("Not impressed at all. The satay was burnt on the outside and raw in the middle.", N),
    ("Parking is a nightmare and the food didn't make up for it. Mediocre at best.", N),
    ("They seated us next to the bins and the food was lukewarm. Wouldn't recommend.", N),
    ("Horrible. The soup was salty beyond belief and the waiter argued with us when we complained.", N),
    ("Expected better. The fish was fishy and the dessert was frozen in the middle.", N),
]


def build_fresh_files(seed: int = 7) -> None:
    """
    Write the unlabelled fresh reviews and the hidden truth file to disk.

    The reviews are shuffled so that positive and negative ones are mixed,
    and the review text is saved WITHOUT labels.

    Parameters
    ----------
    seed : int
        Seed for the shuffle (so the files are identical on every run).
    """
    items = FRESH_REVIEWS[:]
    random.Random(seed).shuffle(items)
    df = pd.DataFrame(
        {"review_id": range(1, len(items) + 1),
         "review": [t for t, _ in items],
         "label": [lab for _, lab in items]}
    )
    FRESH_REVIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df[["review_id", "review"]].to_csv(FRESH_REVIEWS_PATH, index=False)     # what the model may see
    df[["review_id", "label"]].to_csv(FRESH_TRUTH_PATH, index=False)         # kept for validation only
    print(f"Wrote {len(df)} fresh reviews ({(df.label == 1).sum()} positive, "
          f"{(df.label == 0).sum()} negative).")


if __name__ == "__main__":
    build_fresh_files()
