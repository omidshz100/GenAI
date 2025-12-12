import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import io
import time

# --- Model Definitions (same as main.py) ---
Z_DIM = 64

class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(784, 400)
        self.fc2_mu = nn.Linear(400, Z_DIM)
        self.fc2_logvar = nn.Linear(400, Z_DIM)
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
        return torch.tanh(self.fc4(h3))

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 784))
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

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

# --- Helper Functions ---
@st.cache_resource
def load_models(device):
    """Load trained models"""
    vae = VAE().to(device)
    generator = Generator().to(device)
    
    try:
        vae.load_state_dict(torch.load('vae_model.pth', map_location=device))
        generator.load_state_dict(torch.load('generator_model.pth', map_location=device))
        vae.eval()
        generator.eval()
        return vae, generator, True
    except (FileNotFoundError, RuntimeError) as e:
        return vae, generator, False

def generate_images(model, num_images, z_dim, device, model_type="GAN"):
    """Generate images from random noise"""
    with torch.no_grad():
        z = torch.randn(num_images, z_dim).to(device)
        if model_type == "GAN":
            images = model(z).cpu()
        else:  # VAE
            images = model.decode(z).view(-1, 1, 28, 28).cpu()
    return images

def tensor_to_image(tensor_imgs):
    """Convert tensor to displayable image"""
    grid = make_grid(tensor_imgs, nrow=int(np.sqrt(len(tensor_imgs))), padding=2, normalize=True)
    ndarr = grid.mul(255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(ndarr.squeeze() if ndarr.shape[2] == 1 else ndarr)

def interpolate_between_points(model, z1, z2, steps, device, model_type="GAN"):
    """Interpolate between two latent points"""
    alphas = torch.linspace(0, 1, steps)
    images = []
    
    with torch.no_grad():
        for alpha in alphas:
            z = (1 - alpha) * z1 + alpha * z2
            if model_type == "GAN":
                img = model(z).cpu()
            else:  # VAE
                img = model.decode(z).view(-1, 1, 28, 28).cpu()
            images.append(img)
    
    return torch.cat(images, dim=0)

def loss_function_vae(recon_x, x, mu, logvar):
    """VAE loss function"""
    BCE = nn.functional.mse_loss(recon_x, x.view(-1, 784), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

def train_models(epochs, batch_size, lr, device, progress_bar, status_text, log_area, loss_chart):
    """Train VAE and GAN with real-time updates"""
    
    # Data preparation
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize models
    vae = VAE().to(device)
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    
    # Optimizers
    optimizer_vae = optim.Adam(vae.parameters(), lr=lr)
    optimizer_G = optim.Adam(generator.parameters(), lr=lr)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=lr)
    
    # Loss function
    criterion_gan = nn.BCELoss()
    
    # Track losses
    vae_losses = []
    gan_g_losses = []
    gan_d_losses = []
    
    logs = []
    
    for epoch in range(epochs):
        vae_epoch_loss = 0
        g_epoch_loss = 0
        d_epoch_loss = 0
        
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            batch_size_curr = data.size(0)
            
            # Train VAE
            optimizer_vae.zero_grad()
            recon_batch, mu, logvar = vae(data)
            loss_vae = loss_function_vae(recon_batch, data, mu, logvar)
            loss_vae.backward()
            optimizer_vae.step()
            vae_epoch_loss += loss_vae.item()
            
            # Train GAN
            real_labels = torch.ones(batch_size_curr, 1).to(device)
            fake_labels = torch.zeros(batch_size_curr, 1).to(device)
            
            # Train Discriminator
            optimizer_D.zero_grad()
            outputs_real = discriminator(data)
            d_loss_real = criterion_gan(outputs_real, real_labels)
            
            z = torch.randn(batch_size_curr, Z_DIM).to(device)
            fake_images = generator(z)
            outputs_fake = discriminator(fake_images.detach())
            d_loss_fake = criterion_gan(outputs_fake, fake_labels)
            
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()
            
            # Train Generator
            optimizer_G.zero_grad()
            outputs_fake_for_g = discriminator(fake_images)
            g_loss = criterion_gan(outputs_fake_for_g, real_labels)
            g_loss.backward()
            optimizer_G.step()
            
            g_epoch_loss += g_loss.item()
            d_epoch_loss += d_loss.item()
        
        # Calculate average losses
        vae_loss_avg = vae_epoch_loss / len(train_loader.dataset)
        g_loss_avg = g_epoch_loss / len(train_loader)
        d_loss_avg = d_epoch_loss / len(train_loader)
        
        vae_losses.append(vae_loss_avg)
        gan_g_losses.append(g_loss_avg)
        gan_d_losses.append(d_loss_avg)
        
        # Update progress
        progress = (epoch + 1) / epochs
        progress_bar.progress(progress)
        
        # Update status
        status_text.text(f"Epoch {epoch+1}/{epochs} - VAE: {vae_loss_avg:.4f} | G: {g_loss_avg:.4f} | D: {d_loss_avg:.4f}")
        
        # Add log
        log_msg = f"✓ Epoch {epoch+1}/{epochs} | VAE Loss: {vae_loss_avg:.4f} | GAN G_Loss: {g_loss_avg:.4f} D_Loss: {d_loss_avg:.4f}"
        logs.append(log_msg)
        log_area.text_area("Training Logs", "\n".join(logs[-10:]), height=200, key=f"logs_{epoch}")
        
        # Update loss chart every epoch
        if (epoch + 1) % 1 == 0:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            ax1.plot(vae_losses, 'b-', linewidth=2)
            ax1.set_title('VAE Training Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.grid(True, alpha=0.3)
            
            ax2.plot(gan_g_losses, 'g-', label='Generator', linewidth=2)
            ax2.plot(gan_d_losses, 'r-', label='Discriminator', linewidth=2)
            ax2.set_title('GAN Training Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            loss_chart.pyplot(fig)
            plt.close()
    
    # Save models
    torch.save(vae.state_dict(), 'vae_model.pth')
    torch.save(generator.state_dict(), 'generator_model.pth')
    
    return vae, generator, vae_losses, gan_g_losses, gan_d_losses

# --- Streamlit App ---
def main():
    st.set_page_config(page_title="VAE vs GAN Image Generator", layout="wide", page_icon="🎨")
    
    # Header
    st.title("🎨 VAE vs GAN: MNIST Image Generator")
    st.markdown("Interactive interface to explore Variational AutoEncoder and Generative Adversarial Network")
    
    # Sidebar
    st.sidebar.header("⚙️ Settings")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.sidebar.info(f"**Device:** {device}")
    
    # Try to load models (non-blocking)
    try:
        vae, generator, models_loaded = load_models(device)
        if models_loaded:
            st.sidebar.success("✅ Models loaded successfully!")
        else:
            st.sidebar.warning("⚠️ No trained models found. Use the Train Models tab to train new models.")
    except Exception as e:
        models_loaded = False
        vae = VAE().to(device)
        generator = Generator().to(device)
        st.sidebar.warning("⚠️ No trained models found. Use the Train Models tab to train new models.")
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎲 Generate Images", "🔄 Compare Models", "🎭 Interpolation", "🏋️ Train Models", "ℹ️ About"])
    
    # Tab 1: Generate Images
    with tab1:
        st.header("Generate New Images")
        
        if not models_loaded:
            st.warning("⚠️ Please train models first using the 'Train Models' tab")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🎯 GAN Generator")
                num_images_gan = st.slider("Number of images (GAN)", 1, 16, 9, key="gan_num")
                if st.button("Generate with GAN", key="gan_btn"):
                    with st.spinner("Generating..."):
                        gan_images = generate_images(generator, num_images_gan, Z_DIM, device, "GAN")
                        img = tensor_to_image(gan_images)
                        st.image(img, caption="Generated by GAN", use_container_width=True)
            
            with col2:
                st.subheader("🎨 VAE Generator")
                num_images_vae = st.slider("Number of images (VAE)", 1, 16, 9, key="vae_num")
                if st.button("Generate with VAE", key="vae_btn"):
                    with st.spinner("Generating..."):
                        vae_images = generate_images(vae, num_images_vae, Z_DIM, device, "VAE")
                        img = tensor_to_image(vae_images)
                        st.image(img, caption="Generated by VAE", use_container_width=True)
    
    # Tab 2: Compare Models
    with tab2:
        st.header("Side-by-Side Comparison")
        st.markdown("Compare outputs from both models using the **same random seed**")
        
        if not models_loaded:
            st.warning("⚠️ Please train models first using the 'Train Models' tab")
        else:
            seed = st.number_input("Random Seed", min_value=0, max_value=10000, value=42, step=1)
            num_compare = st.slider("Number of images to compare", 4, 16, 9)
            
            if st.button("Generate Comparison"):
                torch.manual_seed(seed)
                
                col1, col2 = st.columns(2)
                
                with st.spinner("Generating comparison..."):
                    # Generate with same seed
                    torch.manual_seed(seed)
                    gan_images = generate_images(generator, num_compare, Z_DIM, device, "GAN")
                    
                    torch.manual_seed(seed)
                    vae_images = generate_images(vae, num_compare, Z_DIM, device, "VAE")
                    
                    with col1:
                        st.subheader("GAN Output")
                        gan_img = tensor_to_image(gan_images)
                        st.image(gan_img, use_container_width=True)
                        st.caption("✨ Typically sharper but may have mode collapse")
                    
                    with col2:
                        st.subheader("VAE Output")
                        vae_img = tensor_to_image(vae_images)
                        st.image(vae_img, use_container_width=True)
                        st.caption("🌈 More diverse but may be blurrier")
    
    # Tab 3: Interpolation
    with tab3:
        st.header("Latent Space Interpolation")
        st.markdown("Smoothly transition between two random points in latent space")
        
        if not models_loaded:
            st.warning("⚠️ Please train models first using the 'Train Models' tab")
        else:
            model_choice = st.radio("Choose Model", ["GAN", "VAE"])
            steps = st.slider("Interpolation Steps", 5, 20, 10)
            
            col1, col2 = st.columns(2)
            
            with col1:
                seed1 = st.number_input("Start Point Seed", 0, 10000, 123, key="seed1")
            with col2:
                seed2 = st.number_input("End Point Seed", 0, 10000, 456, key="seed2")
            
            if st.button("Generate Interpolation"):
                with st.spinner("Creating interpolation..."):
                    # Generate two random latent vectors
                    torch.manual_seed(seed1)
                    z1 = torch.randn(1, Z_DIM).to(device)
                    torch.manual_seed(seed2)
                    z2 = torch.randn(1, Z_DIM).to(device)
                    
                    # Interpolate
                    model = generator if model_choice == "GAN" else vae
                    interp_images = interpolate_between_points(model, z1, z2, steps, device, model_choice)
                    
                    # Display
                    img = tensor_to_image(interp_images)
                    st.image(img, caption=f"Interpolation using {model_choice}", use_container_width=True)
                    st.success(f"✨ Showing {steps} steps from seed {seed1} to seed {seed2}")
    
    # Tab 4: Train Models
    with tab4:
        st.header("🏋️ Train Models")
        st.markdown("Train VAE and GAN models from scratch with real-time progress")
        
        st.warning("⚠️ Training will take several minutes depending on your hardware and settings")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            train_epochs = st.number_input("Epochs", min_value=1, max_value=100, value=20, step=1)
        with col2:
            train_batch_size = st.number_input("Batch Size", min_value=16, max_value=256, value=100, step=16)
        with col3:
            train_lr = st.number_input("Learning Rate", min_value=0.0001, max_value=0.01, value=0.0002, format="%.4f", step=0.0001)
        
        if st.button("🚀 Start Training", type="primary"):
            st.markdown("---")
            st.subheader("Training Progress")
            
            # Create placeholders for real-time updates
            progress_bar = st.progress(0)
            status_text = st.empty()
            log_area = st.empty()
            loss_chart = st.empty()
            
            try:
                # Train with real-time updates
                vae_trained, gen_trained, vae_losses, g_losses, d_losses = train_models(
                    epochs=train_epochs,
                    batch_size=train_batch_size,
                    lr=train_lr,
                    device=device,
                    progress_bar=progress_bar,
                    status_text=status_text,
                    log_area=log_area,
                    loss_chart=loss_chart
                )
                
                st.success("✅ Training completed successfully!")
                st.balloons()
                
                # Generate sample images from trained models
                st.subheader("Sample Generated Images")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**GAN Output**")
                    gan_samples = generate_images(gen_trained, 9, Z_DIM, device, "GAN")
                    st.image(tensor_to_image(gan_samples), use_container_width=True)
                
                with col2:
                    st.markdown("**VAE Output**")
                    vae_samples = generate_images(vae_trained, 9, Z_DIM, device, "VAE")
                    st.image(tensor_to_image(vae_samples), use_container_width=True)
                
                st.info("💾 Models saved as 'vae_model.pth' and 'generator_model.pth'. Reload the app to use them.")
                
            except Exception as e:
                st.error(f"❌ Training failed: {str(e)}")
    
    # Tab 5: About
    with tab5:
        st.header("About This Application")
        
        st.markdown("""
        ### 🎯 What is this?
        This is an interactive interface for comparing **Variational AutoEncoders (VAE)** and 
        **Generative Adversarial Networks (GAN)** trained on the MNIST dataset.
        
        ### 🔍 Key Differences:
        
        | Feature | VAE | GAN |
        |---------|-----|-----|
        | **Training** | Stable, easier to train | Can be unstable, requires careful tuning |
        | **Output Quality** | Blurrier but diverse | Sharper but may suffer from mode collapse |
        | **Latent Space** | Continuous and structured | Less structured |
        | **Use Case** | Data compression, generation | High-quality image generation |
        
        ### 🚀 Features:
        - **Generate Images**: Create new digit images from random noise
        - **Compare Models**: Side-by-side comparison with the same seed
        - **Interpolation**: Explore the latent space smoothly
        - **Train Models**: Train models with real-time progress monitoring
        
        ### 📚 Technical Details:
        - **Latent Dimension**: 64
        - **Dataset**: MNIST (handwritten digits)
        - **Framework**: PyTorch
        - **UI Framework**: Streamlit
        
        ### 🛠️ Usage:
        1. Go to the "Train Models" tab to train new models OR use pre-trained models
        2. Explore generated images in the "Generate Images" tab
        3. Compare VAE vs GAN outputs in the "Compare Models" tab
        4. Visualize latent space in the "Interpolation" tab
        """)
        
        st.info("💡 **Tip**: Try different seeds to explore the diversity of generated images!")

if __name__ == "__main__":
    main()
