import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from audio_dataset import load_audio_dataset
from lyrics_dataset import load_lyrics_dataset
from label_utils import load_genre_labels
from cvae import ConditionalCNNVAE, cvae_loss


# ======================
# Configuration
# ======================
AUDIO_PATH = "../data/JamendoLyrics/mp3"
LYRICS_PATH = "../data/JamendoLyrics/lyrics"
CSV_PATH = "../data/JamendoLyrics/JamendoLyrics.csv"

BATCH_SIZE = 8
EPOCHS = 50
LATENT_DIM = 16
LEARNING_RATE = 1e-3
BETA = 2.0   # beta-VAE effect (important for Hard task)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ======================
# Load datasets
# ======================
X_audio, _ = load_audio_dataset(AUDIO_PATH, max_files=100)
X_lyrics, _ = load_lyrics_dataset(LYRICS_PATH, max_files=100)
y_int, y_onehot, genre_names = load_genre_labels(CSV_PATH, max_samples=100)

# Ensure equal length
N = min(len(X_audio), len(X_lyrics), len(y_onehot))
X_audio = X_audio[:N]
X_lyrics = X_lyrics[:N]
y_onehot = y_onehot[:N]
y_int = y_int[:N]

print("Genres used:", genre_names)
print("Number of samples:", N)


# ======================
# Normalize data
# ======================
X_audio = (X_audio - X_audio.mean()) / (X_audio.std() + 1e-8)

scaler = StandardScaler()
X_lyrics = scaler.fit_transform(X_lyrics)


# ======================
# Convert to tensors
# ======================
X_audio = torch.tensor(X_audio, dtype=torch.float32).unsqueeze(1)
X_lyrics = torch.tensor(X_lyrics, dtype=torch.float32)
y_onehot = torch.tensor(y_onehot, dtype=torch.float32)

dataset = TensorDataset(X_audio, X_lyrics, y_onehot)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# ======================
# Initialize model
# ======================
model = ConditionalCNNVAE(
    audio_latent_dim=LATENT_DIM,
    lyrics_dim=X_lyrics.shape[1],
    num_classes=y_onehot.shape[1]
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# ======================
# Training loop
# ======================
model.train()
for epoch in range(EPOCHS):
    total_loss = 0.0

    for audio, lyrics, labels in dataloader:
        audio = audio.to(DEVICE)
        lyrics = lyrics.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        recon, mu, logvar = model(audio, lyrics, labels)
        loss = cvae_loss(recon, audio, mu, logvar, beta=BETA)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}")


# ======================
# Extract latent vectors
# ======================
model.eval()
with torch.no_grad():
    mu, _ = model.encode(
        X_audio.to(DEVICE),
        X_lyrics.to(DEVICE),
        y_onehot.to(DEVICE)
    )
    latent_vectors = mu.cpu().numpy()


# ======================
# Save results
# ======================
np.save("../results/latent_vectors_hard.npy", latent_vectors)
np.save("../results/labels_hard.npy", y_int)

print("Latent vectors saved to Hard/results/latent_vectors_hard.npy")
print("Labels saved to Hard/results/labels_hard.npy")
