import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import numpy as np

# --- 1. CONFIGURATION (تنظیمات) ---
# تنظیمات اولیه برای اجرا
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 100
LR = 0.0002  # نرخ یادگیری
EPOCHS = 20  # تعداد دفعات آموزش (برای نتیجه بهتر می‌توانید تا 50 بالا ببرید)
Z_DIM = 64   # اندازه فضای نهفته (Latent Dimension)

print(f"Running on device: {DEVICE}")

# --- 2. DATA PREPARATION (آماده‌سازی داده‌ها) ---
# دانلود و پردازش دیتاست MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) # نرمال‌سازی بین -1 و 1
])

train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# --- 3. MODELS (مدل‌ها) ---

# --- Model A: VAE (Variational AutoEncoder) ---
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        # Encoder
        self.fc1 = nn.Linear(784, 400)
        self.fc2_mu = nn.Linear(400, Z_DIM)     # میانگین
        self.fc2_logvar = nn.Linear(400, Z_DIM) # واریانس
        # Decoder
        self.fc3 = nn.Linear(Z_DIM, 400)
        self.fc4 = nn.Linear(400, 784)

    def encode(self, x):
        h1 = torch.relu(self.fc1(x))
        return self.fc2_mu(h1), self.fc2_logvar(h1)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h3 = torch.relu(self.fc3(z))
        return torch.tanh(self.fc4(h3)) # خروجی بین -1 و 1

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 784))
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# --- Model B: GAN (Generative Adversarial Network) ---
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(Z_DIM, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 784),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z).view(-1, 1, 28, 28)

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        flat_img = img.view(-1, 784)
        return self.model(flat_img)

# --- 4. INITIALIZATION (راه‌اندازی) ---
vae = VAE().to(DEVICE)
generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

# بهینه‌سازها (Optimizers)
optimizer_vae = optim.Adam(vae.parameters(), lr=LR)
optimizer_G = optim.Adam(generator.parameters(), lr=LR)
optimizer_D = optim.Adam(discriminator.parameters(), lr=LR)

# توابع هزینه (Loss Functions)
criterion_gan = nn.BCELoss()

def loss_function_vae(recon_x, x, mu, logvar):
    BCE = nn.functional.mse_loss(recon_x, x.view(-1, 784), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# --- 5. TRAINING LOOP (حلقه آموزش) ---
print("Start Training...")

# لیست‌هایی برای ذخیره خطاها جهت رسم نمودار
vae_losses = []
gan_g_losses = []
gan_d_losses = []

for epoch in range(EPOCHS):
    vae_epoch_loss = 0
    g_epoch_loss = 0
    d_epoch_loss = 0
    
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(DEVICE)
        batch_size = data.size(0)

        # === Train VAE ===
        optimizer_vae.zero_grad()
        recon_batch, mu, logvar = vae(data)
        loss_vae = loss_function_vae(recon_batch, data, mu, logvar)
        loss_vae.backward()
        optimizer_vae.step()
        vae_epoch_loss += loss_vae.item()

        # === Train GAN ===
        # برچسب‌های واقعی (1) و ساختگی (0)
        real_labels = torch.ones(batch_size, 1).to(DEVICE)
        fake_labels = torch.zeros(batch_size, 1).to(DEVICE)

        # 1. آموزش Discriminator
        optimizer_D.zero_grad()
        outputs_real = discriminator(data)
        d_loss_real = criterion_gan(outputs_real, real_labels)
        
        z = torch.randn(batch_size, Z_DIM).to(DEVICE)
        fake_images = generator(z)
        outputs_fake = discriminator(fake_images.detach()) # Detach برای اینکه گرادیان به Generator نرود
        d_loss_fake = criterion_gan(outputs_fake, fake_labels)
        
        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        optimizer_D.step()

        # 2. آموزش Generator
        optimizer_G.zero_grad()
        outputs_fake_for_g = discriminator(fake_images)
        g_loss = criterion_gan(outputs_fake_for_g, real_labels) # می‌خواهیم Discriminator را گول بزنیم (برچسب 1)
        g_loss.backward()
        optimizer_G.step()
        
        g_epoch_loss += g_loss.item()
        d_epoch_loss += d_loss.item()

    # میانگین خطا در هر Epoch
    vae_losses.append(vae_epoch_loss / len(train_loader.dataset))
    gan_g_losses.append(g_epoch_loss / len(train_loader))
    gan_d_losses.append(d_epoch_loss / len(train_loader))
    
    print(f"Epoch [{epoch+1}/{EPOCHS}] | VAE Loss: {vae_losses[-1]:.4f} | GAN G_Loss: {gan_g_losses[-1]:.4f} D_Loss: {gan_d_losses[-1]:.4f}")

print("\nTraining completed! Saving models...")
torch.save(vae.state_dict(), 'vae_model.pth')
torch.save(generator.state_dict(), 'generator_model.pth')
print("✅ Models saved successfully: vae_model.pth, generator_model.pth")

# --- 6. VISUALIZATION & COMPARISON (نمایش نتایج) ---

# الف) رسم نمودار خطا (Loss Chart)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(vae_losses, label="VAE Loss")
plt.title("VAE Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(gan_g_losses, label="Generator Loss")
plt.plot(gan_d_losses, label="Discriminator Loss")
plt.title("GAN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

# ب) تولید و مقایسه تصاویر نهایی
vae.eval()
generator.eval()

with torch.no_grad():
    # تولید نویز تصادفی
    z_sample = torch.randn(16, Z_DIM).to(DEVICE)
    
    # خروجی GAN
    gan_imgs = generator(z_sample).cpu()
    
    # خروجی VAE (از فضای نهفته مشابه)
    vae_imgs = vae.decode(z_sample).view(-1, 1, 28, 28).cpu()

# نمایش تصاویر
plt.figure(figsize=(10, 5))

# تصاویر GAN
plt.subplot(1, 2, 1)
plt.axis("off")
plt.title("Generated by GAN (Sharp but Unstable?)")
plt.imshow(np.transpose(make_grid(gan_imgs, nrow=4, padding=2, normalize=True), (1, 2, 0)))

# تصاویر VAE
plt.subplot(1, 2, 2)
plt.axis("off")
plt.title("Generated by VAE (Blurry but Diverse?)")
plt.imshow(np.transpose(make_grid(vae_imgs, nrow=4, padding=2, normalize=True), (1, 2, 0)))

plt.show()

torch.save(vae.state_dict(), 'vae_model.pth')
torch.save(generator.state_dict(), 'generator_model.pth')