"""
CodeAlpha - Task 4: Sentiment Analysis
PROGRAM 1: preprocess.py
=========================
Loads the raw CSV dataset, cleans the text (lowercase, remove URLs/punctuation,
remove stopwords, lemmatize), and saves a clean CSV ready for Program 2.

USAGE:
    Step A (find your column name):
        python preprocess.py --data data/reviews.csv

    Step B (clean it):
        python preprocess.py --data data/reviews.csv --text_col Text
"""

import argparse
import os
import re
import sys

import pandas as pd


def ensure_nltk_data():
    import nltk
    for pkg, path in [
        ("stopwords", "corpora/stopwords.zip"),
        ("wordnet", "corpora/wordnet.zip"),
        ("omw-1.4", "corpora/omw-1.4.zip"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            print(f"Downloading NLTK resource: {pkg} ...")
            nltk.download(pkg, quiet=True)


def clean_text(text, stop_words, lemmatizer):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"<.*?>", " ", text)                       # HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)                    # punctuation/numbers
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 2]
    return " ".join(words)


def main():
    parser = argparse.ArgumentParser(description="Step 1: Clean raw text data")
    parser.add_argument("--data", type=str, required=True, help="Path to raw CSV dataset")
    parser.add_argument("--text_col", type=str, default=None, help="Name of the text column")
    parser.add_argument("--sample", type=int, default=None,
                         help="Optional: randomly sample N rows (useful for huge datasets)")
    parser.add_argument("--out", type=str, default="data/clean_data.csv", help="Path to save cleaned CSV")
    args = parser.parse_args()

    print(f"Loading dataset from {args.data} ...")
    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} rows. Columns: {list(df.columns)}")

    if args.text_col is None:
        print("\nNo --text_col provided. Please re-run with --text_col <column_name>")
        print("Text-like candidates:", [c for c in df.columns if df[c].dtype == object])
        sys.exit(0)

    if args.text_col not in df.columns:
        print(f"ERROR: column '{args.text_col}' not found. Available: {list(df.columns)}")
        sys.exit(1)

    df = df.dropna(subset=[args.text_col]).reset_index(drop=True)
    if args.sample and args.sample < len(df):
        df = df.sample(n=args.sample, random_state=42).reset_index(drop=True)
        print(f"Sampled down to {len(df)} rows.")

    print("Cleaning text (this can take a minute for large datasets) ...")
    ensure_nltk_data()
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    df["clean_text"] = df[args.text_col].apply(lambda t: clean_text(t, stop_words, lemmatizer))
    df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df[[args.text_col, "clean_text"]].to_csv(args.out, index=False)
    print(f"\nSaved cleaned data to {args.out} ({len(df)} rows).")
    print("Next step: run program 2 -> python sentiment_analysis.py")


if __name__ == "__main__":
    main()
