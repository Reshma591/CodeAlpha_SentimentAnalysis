# CodeAlpha_SentimentAnalysis

Task 4 (Data Analytics) — Sentiment Analysis on text data (reviews / tweets / news),
classifying into Positive / Negative / Neutral using VADER (lexicon-based) and a
TF-IDF + Logistic Regression ML model, with visualizations.

This project has **two Python programs**:
- `preprocess.py` — Program 1: cleans the raw text data
- `sentiment_analysis.py` — Program 2: classifies sentiment + generates charts

## 1. Setup (in VS Code terminal)

```bash
cd CodeAlpha_SentimentAnalysis
python -m venv venv

# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

In VS Code: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose the `venv` one.

## 2. Get a dataset

Download a CSV with a text column, e.g. from Kaggle:
- "Amazon Fine Food Reviews"
- "Sentiment140" (tweets)

Place it inside a `data/` folder, e.g. `data/reviews.csv`.

## 3. Run Program 1 — clean the data

First, find your text column name:

```bash
python preprocess.py --data data/reviews.csv
```

This prints all column names. Then run for real, e.g.:

```bash
python preprocess.py --data data/reviews.csv --text_col Text
```

Optional: if the dataset is huge (100k+ rows) and slow, sample it:

```bash
python preprocess.py --data data/reviews.csv --text_col Text --sample 20000
```

This saves `data/clean_data.csv`.

## 4. Run Program 2 — classify + visualize

```bash
python sentiment_analysis.py --data data/clean_data.csv
```

## 5. Output

Everything is saved to `outputs/`:
- `labeled_data.csv` — original text + cleaned text + predicted sentiment
- `sentiment_distribution.png` — bar chart of Positive/Neutral/Negative counts
- `confusion_matrix.png` — how well the ML model matches VADER labels
- `wordcloud_positive.png`, `wordcloud_negative.png`, `wordcloud_neutral.png`
- `classification_report.txt` — precision/recall/F1 per class

## 6. For your submission

- Push this whole folder to GitHub as `CodeAlpha_SentimentAnalysis`
- Include a few sample charts from `outputs/` in your README
- Record a short video walking through the code + charts for LinkedIn
- Write 2-3 sentences of insight from your specific dataset (e.g. "80% of
  reviews were positive; negative reviews mostly complained about X")
