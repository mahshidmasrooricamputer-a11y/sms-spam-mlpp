import re
import pandas as pd
from datasets import load_dataset


def _detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    """ستون متن و ستون برچسب را در دیتاست پیدا می‌کند (حساس به بزرگ/کوچک بودن حروف نیست)."""
    text_candidates = ["text", "message", "sms", "v2", "content", "body"]
    label_candidates = ["label", "category", "class", "v1", "target", "tag"]

    lower_to_orig = {col.lower(): col for col in df.columns}

    text_col = next(
        (lower_to_orig[c] for c in text_candidates if c in lower_to_orig), None
    )
    label_col = next(
        (lower_to_orig[c] for c in label_candidates if c in lower_to_orig), None
    )

    if text_col is None or label_col is None:
        raise ValueError(
            f"ستون متن یا برچسب پیدا نشد. ستون‌های موجود: {list(df.columns)}"
        )
    return text_col, label_col


def load_and_clean_dataset(
    repo_id: str = "Mustafaege/sms-spam-balanced",
    use_all_splits: bool = True,
    split: str = "train",
) -> pd.DataFrame:
    """دیتاست را از Hugging Face می‌خواند و برای TF-IDF و MLP آماده می‌کند."""
    ds_dict = load_dataset(repo_id)

    if use_all_splits:
        frames = [ds_dict[s].to_pandas() for s in ds_dict.keys()]
        df = pd.concat(frames, ignore_index=True)
    else:
        chosen_split = split if split in ds_dict else list(ds_dict.keys())[0]
        df = ds_dict[chosen_split].to_pandas()

    text_col, label_col = _detect_columns(df)
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})

    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"]).copy()

    if pd.api.types.is_numeric_dtype(df["label"]):
        df["target"] = df["label"].astype(int)
        df = df[df["target"].isin([0, 1])]
        df["label"] = df["target"].map({0: "ham", 1: "spam"})
    else:
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        df = df[df["label"].isin(["ham", "spam"])]
        df["target"] = df["label"].map({"ham": 0, "spam": 1})

    df["clean_text"] = df["text"].astype(str).apply(clean_text)

    return df[["text", "clean_text", "label", "target"]]


def clean_text(text: str) -> str:
    """پاکسازی ساده و مؤثر متن پیامک برای بردارسازی TF-IDF."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


if __name__ == "__main__":
    data = load_and_clean_dataset()
    print("تعداد کل نمونه‌های تمیز:", len(data))
    print("\nتعداد هر کلاس:")
    print(data["label"].value_counts())
    print("\nنمونه اول:")
    print(data.iloc[0])