import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer


def clean_text(text):
    """
    Minimal text cleaning for lyrics.
    """
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_lyrics_dataset(lyrics_dir, max_files=100):
    """
    Load lyrics text files and return TF-IDF embeddings.
    """
    texts = []
    filenames = []

    for file in os.listdir(lyrics_dir):
        if file.lower().endswith(".txt"):
            path = os.path.join(lyrics_dir, file)
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
                text = clean_text(text)

                if len(text) > 0:
                    texts.append(text)
                    filenames.append(file)

        if len(texts) >= max_files:
            break

    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words="english"
    )
    X_lyrics = vectorizer.fit_transform(texts).toarray()

    return X_lyrics, filenames


if __name__ == "__main__":
    lyrics_path = "../data/JamendoLyrics/lyrics"
    X_lyrics, names = load_lyrics_dataset(lyrics_path)

    print("Lyrics samples:", X_lyrics.shape)
