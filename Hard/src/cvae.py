import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalCNNVAE(nn.Module):
    def __init__(self, audio_latent_dim=16, lyrics_dim=500, num_classes=5):
        super().__init__()

        # -------------------------
        # Audio Encoder (CNN)
        # -------------------------
        self.conv1 = nn.Conv2d(1, 16, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, stride=2, padding=1)

        self.fc_audio = nn.Linear(64 * 16 * 16, 128)

        # -------------------------
        # Lyrics Encoder
        # -------------------------
        self.fc_lyrics = nn.Linear(lyrics_dim, 128)

        # -------------------------
        # Conditional Latent Space
        # -------------------------
        self.fc_mu = nn.Linear(256 + num_classes, audio_latent_dim)
        self.fc_logvar = nn.Linear(256 + num_classes, audio_latent_dim)

        # -------------------------
        # Decoder (Audio)
        # -------------------------
        self.fc_decode = nn.Linear(audio_latent_dim + num_classes, 64 * 16 * 16)

        self.deconv1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1)
        self.deconv3 = nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1)

    def encode(self, audio, lyrics, labels):
        x = F.relu(self.conv1(audio))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.view(x.size(0), -1)
        audio_feat = F.relu(self.fc_audio(x))
        lyrics_feat = F.relu(self.fc_lyrics(lyrics))

        combined = torch.cat([audio_feat, lyrics_feat, labels], dim=1)

        mu = self.fc_mu(combined)
        logvar = self.fc_logvar(combined)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, labels):
        z = torch.cat([z, labels], dim=1)
        x = F.relu(self.fc_decode(z))
        x = x.view(-1, 64, 16, 16)

        x = F.relu(self.deconv1(x))
        x = F.relu(self.deconv2(x))
        x = self.deconv3(x)
        return x

    def forward(self, audio, lyrics, labels):
        mu, logvar = self.encode(audio, lyrics, labels)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, labels)
        return recon, mu, logvar


def cvae_loss(recon_x, x, mu, logvar, beta=1.0):
    recon_loss = F.mse_loss(recon_x, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl
