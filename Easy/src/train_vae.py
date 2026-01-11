import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from dataset import load_dataset
from vae import VAE, vae_loss


# ======================
# Configuration
# ======================
DATA_PATH = "../data/MIR-1K/UndividedWavfile"
BATCH_SIZE = 16
EPOCHS = 50
LATENT_DIM = 8
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ======================
# Load & normalize data
# ======================
X, filenames = load_dataset(DATA_PATH)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X = torch.tensor(X, dtype=torch.float32)

dataset = TensorDataset(X)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# ======================
# Initialize VAE
# ======================
model = VAE(input_dim=X.shape[1], latent_dim=LATENT_DIM).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# ======================
# Training loop
# ======================
model.train()
for epoch in range(EPOCHS):
    total_loss = 0.0

    for batch in dataloader:
        x = batch[0].to(DEVICE)

        optimizer.zero_grad()
        recon_x, mu, logvar = model(x)
        loss = vae_loss(recon_x, x, mu, logvar)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}")


# ======================
# Extract latent vectors
# ======================
model.eval()
with torch.no_grad():
    mu, _ = model.encode(X.to(DEVICE))
    latent_vectors = mu.cpu().numpy()


# ======================
# Save results
# ======================
np.save("../results/latent_vectors.npy", latent_vectors)
print("Latent vectors saved to Easy/results/latent_vectors.npy")
