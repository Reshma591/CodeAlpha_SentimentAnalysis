"""
CodeAlpha - Task 4: Sentiment Analysis
PROGRAM 2: sentiment_analysis.py
==================================
Reads the CLEANED CSV produced by Program 1 (preprocess.py), then:
  1. Labels sentiment using VADER (lexicon-based)
  2. Trains a TF-IDF + Logistic Regression ML classifier
  3. Generates charts (distribution, confusion matrix, word clouds)
  4. Saves the final labeled dataset + reports to outputs/

USAGE:
    python sentiment_analysis.py --data data/clean_data.csv
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # safe for saving files without a display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def ensure_nltk_data():
    import nltk
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        print("Downloading NLTK resource: vader_lexicon ...")
        nltk.download("vader_lexicon", quiet=True)


def label_sentiment_vader(text, sia):
    score = sia.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


def main():
    parser = argparse.ArgumentParser(description="Step 2: Classify sentiment + visualize")
    parser.add_argument("--data", type=str, default="data/clean_data.csv",
                         help="Path to cleaned CSV (output of preprocess.py)")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output folder")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print(f"Loading cleaned dataset from {args.data} ...")
    df = pd.read_csv(args.data)
    df = df.dropna(subset=["clean_text"]).reset_index(drop=True)
    df["clean_text"] = df["clean_text"].astype(str)
    print(f"Loaded {len(df)} cleaned rows.")

    # ---- 1. Lexicon-based sentiment (VADER) ----
    print("Running VADER sentiment labeling ...")
    ensure_nltk_data()
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    df["sentiment"] = df["clean_text"].apply(lambda t: label_sentiment_vader(t, sia))

    print("\nSentiment distribution (VADER):")
    print(df["sentiment"].value_counts())

    # ---- 2. ML-based classification (trained on VADER labels) ----
    print("\nTraining TF-IDF + Logistic Regression classifier ...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)

    report = classification_report(y_test, preds)
    print("\nClassification Report:\n", report)
    with open(os.path.join(args.outdir, "classification_report.txt"), "w") as f:
        f.write(report)

    # ---- 3. Visualizations ----
    print("Generating charts ...")
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    order = ["Positive", "Neutral", "Negative"]
    sns.countplot(x="sentiment", data=df, order=order, palette="viridis")
    plt.title("Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "sentiment_distribution.png"), dpi=150)
    plt.close()

    cm = confusion_matrix(y_test, preds, labels=order)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=order, yticklabels=order)
    plt.title("Confusion Matrix (ML model vs VADER labels)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "confusion_matrix.png"), dpi=150)
    plt.close()

    try:
        from wordcloud import WordCloud
        for sentiment in order:
            text_blob = " ".join(df[df["sentiment"] == sentiment]["clean_text"])
            if not text_blob.strip():
                continue
            wc = WordCloud(width=900, height=450, background_color="white", max_words=150).generate(text_blob)
            plt.figure(figsize=(9, 4.5))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"Most Common Words - {sentiment}")
            plt.tight_layout()
            plt.savefig(os.path.join(args.outdir, f"wordcloud_{sentiment.lower()}.png"), dpi=150)
            plt.close()
    except ImportError:
        print("wordcloud not installed, skipping word clouds.")

    # ---- 4. Save final labeled dataset ----
    out_csv = os.path.join(args.outdir, "labeled_data.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved labeled dataset to {out_csv}")
    print(f"All charts and reports saved in: {args.outdir}/")
    print("\nDone! Project complete.")


if __name__ == "__main__":
    main()
