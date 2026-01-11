import os
import librosa
import numpy as np

def extract_mel_spectrogram(
    file_path,
    sr=22050,
    n_mels=128,
    n_fft=2048,
    hop_length=512,
    max_len=128
):
    y, sr = librosa.load(file_path, sr=sr)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < max_len:
        pad_width = max_len - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode="constant")
    else:
        mel_db = mel_db[:, :max_len]

    return mel_db


def load_audio_dataset(audio_dir, max_files=100):
    features = []
    filenames = []

    for file in os.listdir(audio_dir):
        if file.lower().endswith(".mp3"):
            path = os.path.join(audio_dir, file)
            mel = extract_mel_spectrogram(path)
            features.append(mel)
            filenames.append(file)

        if len(features) >= max_files:
            break

    return np.array(features), filenames


if __name__ == "__main__":
    audio_path = "../data/JamendoLyrics/mp3"
    X_audio, names = load_audio_dataset(audio_path)
    print("Audio samples:", X_audio.shape)
