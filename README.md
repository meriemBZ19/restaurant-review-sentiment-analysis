# Restaurant Review Sentiment Analysis

**Module:** 6COM2000 – Advanced Artificial Intelligence
**Student:** Meriem Boudebza
**Student ID:** SCSJ2400312

## 1. Project Overview

This project develops a machine learning system that analyses restaurant customer reviews and identifies whether their opinions are positive or negative.

The system uses Natural Language Processing (NLP) to process customer feedback and a custom-built Multinomial Naive Bayes classifier to predict sentiment.

The project also explores how different text preprocessing techniques affect classification performance.

## 2. Project Objectives

The main objectives are:

- Develop a sentiment classification system for restaurant reviews.
- Apply text preprocessing techniques to clean customer reviews.
- Implement a Bag-of-Words model to convert text into numerical features.
- Build a Multinomial Naive Bayes classifier.
- Evaluate the model using different performance metrics.
- Predict sentiment for new customer reviews.
- Identify negative reviews that may require customer-support follow-up.

## 3. Technologies Used

- **Python** – Main programming language.
- **NumPy** – Numerical calculations.
- **Pandas** – Dataset management and processing.
- **SciPy** – Sparse matrix operations.
- **Matplotlib** – Data visualisation.
- **Scikit-learn** – Reference models and performance cross-checking.
- **Natural Language Processing (NLP)** – Text processing and sentiment analysis.

## 4. Main Features

### Text Preprocessing

- Text cleaning and tokenisation.
- Stop-word removal.
- Word stemming.
- Negation handling.
- Unigram and bigram extraction.

### Machine Learning

- Custom Multinomial Naive Bayes implementation.
- Bag-of-Words feature extraction.
- Hyperparameter tuning.
- Five-fold cross-validation.

### Model Evaluation

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Receiver Operating Characteristic (ROC) Area Under the Curve (AUC).

### Fresh Review Prediction

- Classifies new restaurant reviews.
- Predicts positive or negative sentiment.
- Provides prediction confidence.
- Generates a list of negative reviews for customer-support follow-up.

### Interactive Demonstration

Users can enter their own restaurant reviews through the command line and receive sentiment predictions.

## 5. Project Results

The final model achieved the following results on the held-out test dataset:

| Evaluation Metric | Result |
| ----------------- | -----: |
| Accuracy          | 96.75% |
| Macro Precision   | 96.99% |
| Macro Recall      | 96.27% |
| Macro F1-score    | 96.60% |
| ROC AUC           | 96.93% |

The dataset contains 2,000 labelled restaurant reviews, divided into 1,600 training reviews and 400 testing reviews.

**Dataset note:** The training reviews were generated using sentence templates for this academic project. They include variations such as negation, mixed opinions, spelling errors and punctuation. Therefore, the results should be interpreted as performance on this project dataset, not as proof of equivalent performance on real-world restaurant reviews.

## 6. Project Structure

```text
restaurant-review-sentiment-analysis/
│
├── data/
│   ├── restaurant_reviews.csv
│   ├── fresh_reviews.csv
│   └── fresh_reviews_truth.csv
│
├── outputs/
│   ├── figures/
│   ├── sentiment_model.pkl
│   ├── results.json
│   ├── training_log.txt
│   ├── fresh_reviews_labelled.csv
│   └── callback_list_negative_reviews.csv
│
├── src/
│   ├── bag_of_words.py
│   ├── config.py
│   ├── data_generation.py
│   ├── evaluation.py
│   ├── fresh_reviews.py
│   ├── naive_bayes.py
│   ├── pipeline.py
│   └── preprocessing.py
│
├── tests/
│   └── test_project.py
│
├── train.py
├── predict_fresh.py
├── demo.py
├── requirements.txt
└── README.md
```

## 7. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/restaurant-review-sentiment-analysis.git
```

### Step 2: Open the project folder

```bash
cd restaurant-review-sentiment-analysis
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

## 8. How to Run the Project

Run the commands from the main project folder.

### Train the model

```bash
python train.py
```

This runs the complete training and evaluation process, including preprocessing experiments, parameter tuning and model evaluation.

### Predict fresh reviews

```bash
python predict_fresh.py
```

This classifies the new customer reviews and generates a separate list of negative reviews.

### Run the interactive demonstration

```bash
python demo.py
```

You can enter a restaurant review and receive its predicted sentiment and confidence.

To run the built-in examples:

```bash
python demo.py --examples
```

### Run unit tests

```bash
python -m unittest discover -s tests -v
```

## 9. Academic Report

The project includes an academic report:

`SCSJ2400312_MeriemBoudebza_6COM2000_Report.pdf`

It documents the project methodology, implementation, experiments and results.

## 10. Learning Outcomes

Through this project, I explored:

- The fundamentals of Natural Language Processing.
- Text preprocessing and feature extraction.
- How the Naive Bayes algorithm works.
- How machine learning models are trained and evaluated.
- The importance of handling negation in sentiment analysis.
- Model testing, performance comparison and error analysis.
- Applying Python to develop a complete machine learning project.

## 11. Author

**Meriem Boudebza**

BSc Computer Science (AI), SEGi University / University of Hertfordshire

Computer Science – Artificial Intelligence Student

**Module:** 6COM2000 – Advanced Artificial Intelligence

---

*This project was developed as part of the 6COM2000 Advanced Artificial Intelligence module.*
