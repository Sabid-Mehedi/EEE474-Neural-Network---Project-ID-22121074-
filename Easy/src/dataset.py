import os
import librosa
import numpy as np

def extract_mfcc(file_path, sr=22050, n_mfcc=20):
    """
    Load an audio file and extract mean MFCC features.
    """
    y, sr = librosa.load(file_path, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc.T, axis=0)
    return mfcc_mean


def load_dataset(data_dir):
    """
    Load all WAV files from a directory and extract MFCC features.
    """
    features = []
    filenames = []

    for file in os.listdir(data_dir):
        if file.lower().endswith(".wav"):
            file_path = os.path.join(data_dir, file)
            mfcc = extract_mfcc(file_path)
            features.append(mfcc)
            filenames.append(file)

    return np.array(features), filenames


if __name__ == "__main__":
    # IMPORTANT: folder name is MIR-1K (with hyphen)
    data_path = "../data/MIR-1K/UndividedWavfile"

    X, names = load_dataset(data_path)
    print("Loaded samples:", X.shape)
