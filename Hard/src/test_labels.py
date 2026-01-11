from label_utils import load_genre_labels

labels, onehot, classes = load_genre_labels(
    "../data/JamendoLyrics/JamendoLyrics.csv",
    max_samples=10
)

print("Integer labels:", labels)
print("One-hot shape:", onehot.shape)
print("Genres:", classes)
