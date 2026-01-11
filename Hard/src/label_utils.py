import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


def load_genre_labels(csv_path, max_samples=None):
    """
    Load genre labels and return:
    - integer encoded labels
    - one-hot encoded labels
    - label names
    """
    meta = pd.read_csv(csv_path)

    if max_samples is not None:
        meta = meta.iloc[:max_samples]

    genres = meta["Genre"].astype(str).values.reshape(-1, 1)

    label_encoder = LabelEncoder()
    int_labels = label_encoder.fit_transform(genres.ravel())

    onehot_encoder = OneHotEncoder(sparse_output=False)
    onehot_labels = onehot_encoder.fit_transform(int_labels.reshape(-1, 1))

    return int_labels, onehot_labels, label_encoder.classes_
