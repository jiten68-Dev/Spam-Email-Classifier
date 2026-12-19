import html
import os
import re
import pandas as pd


def load_data(file_path="data/dataset.csv"):
    if os.path.exists(file_path):
        data = pd.read_csv(file_path)
    elif os.path.exists("data/SMSSpamCollection"):
        data = pd.read_csv("data/SMSSpamCollection", sep="\t", names=["label", "message"])
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        data.to_csv(file_path, index=False)
        print(f"Generated {file_path} from data/SMSSpamCollection")
    else:
        raise FileNotFoundError(f"Neither {file_path} nor data/SMSSpamCollection was found.")

    data = data.dropna(subset=["label", "message"]).copy()
    data.columns = data.columns.str.strip()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str)
    data = data[data["label"].isin(["ham", "spam"])].reset_index(drop=True)
    return data


def strip_html(text):
    """Remove HTML scripts, styles, comments, tags, and decode HTML entities."""
    text = str(text)
    # Decode entities first so encoded tags like &lt;script&gt; are handled too
    text = html.unescape(text)
    # Remove <script>, <style>, and <head> blocks entirely
    text = re.sub(r'<(script|style|head)[^>]*>.*?</\1>', ' ', text, flags=re.I | re.S)
    # Remove HTML comments
    text = re.sub(r'<!--.*?-->', ' ', text, flags=re.S)
    # Remove remaining HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Decode any double-escaped entities
    text = html.unescape(text)
    return text


def clean_text(text):
    """
    Clean raw email/SMS text for ML classification:
    - Strips HTML, CSS/JS blocks, URLs, email addresses, and boilerplate noise.
    - Preserves meaningful context words and normalizes whitespace.
    """
    text = strip_html(text)

    # Remove URLs and email addresses (avoid biasing on http/com/org/etc.)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text, flags=re.I)
    text = re.sub(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b', ' ', text)

    # Strip web/email boilerplate tokens
    text = re.sub(
        r'\b(http|https|www|com|org|net|html|htm|href|nbsp|font|family|rgba|serif|sans|padding|margin|border|width|height|align|bgcolor|charset|utf)\b',
        ' ',
        text,
        flags=re.I
    )

    # Preserve currency signal cleanly before removing punctuation
    text = re.sub(r'(\$|£|€|₹|\brs\.?\s*\d+|\busd\b|\binr\b)', ' currencyamount ', text, flags=re.I)

    # Retain letters and spaces, lowercase, normalize whitespace
    text = re.sub(r'[^a-zA-Z\s]', ' ', text).lower()
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def prepare_email_text(subject, body, max_body_words=300):
    """
    Properly combine email subject and body for classification.
    Cleans HTML/formatting noise and caps extremely long bodies to keep focus.
    """
    clean_subj = clean_text(subject or "")
    body_tokens = clean_text(body or "").split()[:max_body_words]
    parts = []
    if clean_subj:
        parts.append(clean_subj)
    if body_tokens:
        parts.append(" ".join(body_tokens))
    return " ".join(parts).strip()


if __name__ == "__main__":
    data = load_data("data/dataset.csv")
    data["message"] = data["message"].apply(clean_text)
    print(data.head())
    print("\nDataset shape:", data.shape)
    print("\nLabels:")
    print(data["label"].value_counts())
