import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from audio_dataset import load_audio_dataset
from lyrics_dataset import load_lyrics_dataset
from cnn_vae import CNNVAE, vae_loss


# ======================
# Configuration
# ======================
AUDIO_PATH = "../data/JamendoLyrics/mp3"
LYRICS_PATH = "../data/JamendoLyrics/lyrics"

BATCH_SIZE = 8
EPOCHS = 40
LATENT_DIM = 16
LEARNING_RATE = 1e-3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ======================
# Load datasets
# ======================
X_audio, audio_files = load_audio_dataset(AUDIO_PATH, max_files=100)
X_lyrics, lyric_files = load_lyrics_dataset(LYRICS_PATH, max_files=100)

# Ensure same number of samples
N = min(len(X_audio), len(X_lyrics))
X_audio = X_audio[:N]
X_lyrics = X_lyrics[:N]

# ----------------------
# Normalize audio
# ----------------------
X_audio = (X_audio - X_audio.mean()) / (X_audio.std() + 1e-8)

# ----------------------
# Normalize lyrics
# ----------------------
scaler = StandardScaler()
X_lyrics = scaler.fit_transform(X_lyrics)

# ----------------------
# Convert to tensors
# ----------------------
X_audio = torch.tensor(X_audio, dtype=torch.float32).unsqueeze(1)
X_lyrics = torch.tensor(X_lyrics, dtype=torch.float32)

dataset = TensorDataset(X_audio, X_lyrics)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# ======================
# Initialize model
# ======================
model = CNNVAE(audio_latent_dim=LATENT_DIM, lyrics_dim=X_lyrics.shape[1]).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# ======================
# Training loop
# ======================
model.train()
for epoch in range(EPOCHS):
    total_loss = 0.0

    for audio_batch, lyrics_batch in dataloader:
        audio_batch = audio_batch.to(DEVICE)
        lyrics_batch = lyrics_batch.to(DEVICE)

        optimizer.zero_grad()
        recon_audio, mu, logvar = model(audio_batch, lyrics_batch)
        loss = vae_loss(recon_audio, audio_batch, mu, logvar)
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
    mu, _ = model.encode(X_audio.to(DEVICE), X_lyrics.to(DEVICE))
    latent_vectors = mu.cpu().numpy()


# ======================
# Save results
# ======================
np.save("../results/latent_vectors_medium.npy", latent_vectors)
print("Latent vectors saved to Medium/results/latent_vectors_medium.npy")
