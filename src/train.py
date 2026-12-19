from pathlib import Path
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier

from preprocess import load_and_clean_dataset


def main():
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    # ۱. بارگذاری و پیش‌پردازش دیتاست از Hugging Face
    df = load_and_clean_dataset()
    X = df["clean_text"]
    y = df["target"].astype(int)

    # ۲. تقسیم داده به آموزش (80%) و تست (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ۳. تبدیل متن به بردار عددی با TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # ۴. ساخت و آموزش مدل MLP
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=32,
        learning_rate_init=1e-3,
        max_iter=30,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    mlp_model.fit(X_train_tfidf, y_train)

    # ۵. پیش‌بینی و ارزیابی روی داده تست
    y_pred = mlp_model.predict(X_test_tfidf)

    print("=== نتایج ارزیابی مدل MLP روی داده تست ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score : {f1_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix (ردیف: واقعی [Ham, Spam] | ستون: پیش‌بینی [Ham, Spam]):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Ham (0)", "Spam (1)"]))

    # ۶. ذخیره بردارساز و مدل
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.pkl")
    joblib.dump(mlp_model, models_dir / "mlp_spam_model.pkl")
    print(f"\nمدل و TF-IDF در پوشه '{models_dir}' ذخیره شدند.")


if __name__ == "__main__":
    main()