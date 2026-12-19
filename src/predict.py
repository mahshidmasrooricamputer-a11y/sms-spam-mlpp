from pathlib import Path
import joblib

from preprocess import clean_text


def load_artifacts(models_dir: Path = Path("models")):
    vectorizer_path = models_dir / "tfidf_vectorizer.pkl"
    model_path = models_dir / "mlp_spam_model.pkl"

    if not vectorizer_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            "فایل‌های مدل پیدا نشدند. ابتدا `python src/train.py` را اجرا کن."
        )

    vectorizer = joblib.load(vectorizer_path)
    model = joblib.load(model_path)
    return vectorizer, model


def predict_sms(messages: list[str]):
    vectorizer, model = load_artifacts()
    cleaned = [clean_text(msg) for msg in messages]
    features = vectorizer.transform(cleaned)

    preds = model.predict(features)
    probs = model.predict_proba(features)

    results = []
    for msg, pred, prob in zip(messages, preds, probs):
        label = "spam" if int(pred) == 1 else "ham"
        confidence = float(prob[int(pred)])
        results.append((msg, label, confidence))
    return results


if __name__ == "__main__":
    samples = [
        "Congratulations! You won a $1000 gift card. Claim now at http://bit.ly/win",
        "Hey, are we still meeting at 5 PM for the database project?",
        "URGENT: Your bank account is suspended. Verify your details immediately.",
        "Can you send me the notes from today's lecture?",
    ]

    for msg, label, conf in predict_sms(samples):
        print(f"[{label.upper():4s} | {conf:.2%}] {msg}")