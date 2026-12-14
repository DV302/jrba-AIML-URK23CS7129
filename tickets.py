"""Task 3: Classify Malligai Fibernet support tickets with human fallback."""

import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    """Lowercase text, replace non-alphanumeric chars with spaces, and normalize whitespace."""
    cleaned = re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def build_text_model():
    """Return the exact TF-IDF + MultinomialNB ticket classification pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


def train_and_evaluate(df):
    """Split tickets 75/25 stratified, train the model, and return metrics and test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "macro_f1": round(float(f1_score(y_test, pred, average="macro", zero_division=0)), 3),
    }
    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    """Return top n words/bigrams by feature_log_prob_ for category, ties broken A-Z."""
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]
    words = tfidf.get_feature_names_out()
    class_idx = list(nb.classes_).index(category)
    log_probs = nb.feature_log_prob_[class_idx]
    ranked = sorted(zip(log_probs, words), key=lambda item: (-item[0], item[1]))
    return [str(word) for _, word in ranked[:n]]


# AI-assisted (Gemini), checked by me
def predict_ticket(model, text, min_confidence=0.5):
    """Predict category and rounded probability, routing low confidence to needs_human."""
    probs = model.predict_proba([text])[0]
    best_idx = int(probs.argmax())
    best_prob = float(probs[best_idx])
    category = str(model.classes_[best_idx])
    if best_prob < min_confidence:
        category = "needs_human"
    return category, round(best_prob, 2)


def main(argv=None):
    """Train on all support tickets and classify a CLI ticket string."""
    args = sys.argv[1:] if argv is None else argv
    if not args or not " ".join(args).strip():
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    text = " ".join(args)
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])
    category, prob = predict_ticket(model, text)
    if category == "needs_human":
        print(f"needs_human ({prob:.2f}) - send to a support agent")
    else:
        print(f"{category} ({prob:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
