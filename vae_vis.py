import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np
from typing import Tuple

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

class Encoder(nn.Module):
    def __init__(self, latent_dim: int = 2):
        super(Encoder, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(128 * 4 * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim: int = 2):
        super(Decoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.ReLU(),
        )
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(x.size(0), 128, 4, 4)
        x = self.deconv_layers(x)
        return x


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 2):
        super(VAE, self).__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar


def vae_loss(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    recon_loss = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum') / x.size(0)
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    total_loss = recon_loss + kl_div
    return total_loss, recon_loss, kl_div


class TrainingVisualizer:
    def __init__(self, num_epochs: int):
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(14, 6))
        self.fig.suptitle('VAE 训练过程可视化', fontsize=16, fontweight='bold')
        
        self.recon_losses = []
        self.kl_losses = []
        self.num_epochs = num_epochs
        
        plt.ion()
        plt.show()

    def update_images(self, original: torch.Tensor, reconstructed: torch.Tensor, epoch: int):
        self.ax1.clear()
        original = original.cpu().detach().numpy()
        reconstructed = reconstructed.cpu().detach().numpy()
        
        n = min(8, original.shape[0])
        
        combined = np.zeros((2 * 28, n * 28))
        for i in range(n):
            combined[0:28, i*28:(i+1)*28] = original[i, 0]
            combined[28:56, i*28:(i+1)*28] = reconstructed[i, 0]
        
        self.ax1.imshow(combined, cmap='gray')
        self.ax1.set_title(f'原始 vs 重构 (Epoch {epoch+1})')
        self.ax1.set_xticks([])
        self.ax1.set_yticks([14, 42])
        self.ax1.set_yticklabels(['原始', '重构'])
        self.ax1.set_ylabel('')

    def update_losses(self, recon_loss: float, kl_loss: float, epoch: int):
        self.recon_losses.append(recon_loss)
        self.kl_losses.append(kl_loss)
        
        self.ax2.clear()
        epochs = range(1, len(self.recon_losses) + 1)
        
        self.ax2.plot(epochs, self.recon_losses, 'b-', linewidth=2, label='重构损失 (BCE)')
        self.ax2.plot(epochs, self.kl_losses, 'r-', linewidth=2, label='KL 散度')
        self.ax2.set_xlabel('Epoch')
        self.ax2.set_ylabel('损失值')
        self.ax2.set_title('训练损失曲线')
        self.ax2.legend(loc='upper right')
        self.ax2.grid(True, alpha=0.3)
        self.ax2.set_xlim(1, self.num_epochs)

    def draw(self):
        self.fig.tight_layout()
        self.fig.subplots_adjust(top=0.88)
        plt.draw()
        plt.pause(0.01)

    def close(self):
        plt.ioff()
        plt.close(self.fig)


def get_data_loaders(batch_size: int = 128) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    train_dataset = datasets.FashionMNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root='./data', train=False, download=True, transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader


def train(model: VAE, train_loader: DataLoader, test_loader: DataLoader, 
          epochs: int = 10, lr: float = 1e-3) -> VAE:
    optimizer = optim.Adam(model.parameters(), lr=lr)
    visualizer = TrainingVisualizer(epochs)
    
    print(f"开始训练，共 {epochs} 个 epoch...")
    
    for epoch in range(epochs):
        model.train()
        total_recon_loss = 0
        total_kl_loss = 0
        total_batches = 0
        
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            optimizer.zero_grad()
            
            recon_batch, mu, logvar = model(data)
            loss, recon_loss, kl_div = vae_loss(recon_batch, data, mu, logvar)
            
            loss.backward()
            optimizer.step()
            
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_div.item()
            total_batches += 1
        
        avg_recon_loss = total_recon_loss / total_batches
        avg_kl_loss = total_kl_loss / total_batches
        
        model.eval()
        with torch.no_grad():
            sample_data, _ = next(iter(test_loader))
            sample_data = sample_data[:8].to(device)
            recon_data, _, _ = model(sample_data)
        
        visualizer.update_images(sample_data, recon_data, epoch)
        visualizer.update_losses(avg_recon_loss, avg_kl_loss, epoch)
        visualizer.draw()
        
        print(f"Epoch {epoch+1}/{epochs} - 重构损失: {avg_recon_loss:.4f}, KL散度: {avg_kl_loss:.4f}")
    
    visualizer.close()
    print("训练完成!")
    return model


def latent_space_grid(model: VAE, range_min: float = -3, range_max: float = 3, 
                       step: float = 0.5):
    print("\n生成潜在空间网格采样图像...")
    
    model.eval()
    grid_size = int((range_max - range_min) / step) + 1
    
    x_coords = np.linspace(range_min, range_max, grid_size)
    y_coords = np.linspace(range_min, range_max, grid_size)
    
    big_image = np.zeros((grid_size * 28, grid_size * 28))
    
    with torch.no_grad():
        for i, x in enumerate(x_coords):
            for j, y in enumerate(y_coords):
                z = torch.tensor([[x, y]], dtype=torch.float32).to(device)
                generated = model.decoder(z)
                img = generated.cpu().numpy()[0, 0]
                big_image[j*28:(j+1)*28, i*28:(i+1)*28] = img
    
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(big_image, cmap='gray', origin='lower',
                   extent=[range_min, range_max, range_min, range_max])
    
    tick_interval = 1
    ax.set_xticks(np.arange(range_min, range_max + 0.1, tick_interval))
    ax.set_yticks(np.arange(range_min, range_max + 0.1, tick_interval))
    ax.set_xlabel('z1')
    ax.set_ylabel('z2')
    ax.set_title('2D 潜在空间网格采样生成的图像', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, color='white', linestyle='--')
    
    fig.colorbar(im, ax=ax, shrink=0.8, label='像素值')
    plt.tight_layout()
    plt.show()
    print("潜在空间网格采样完成!")


def latent_space_scatter(model: VAE, test_loader: DataLoader):
    print("\n生成测试集潜在空间散点图...")
    
    class_names = ['T恤/上衣', '裤子', '套头衫', '连衣裙', '外套',
                   '凉鞋', '衬衫', '运动鞋', '包', '短靴']
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    model.eval()
    all_z = []
    all_labels = []
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(device)
            mu, _ = model.encoder(data)
            all_z.append(mu.cpu().numpy())
            all_labels.append(labels.numpy())
    
    all_z = np.concatenate(all_z)
    all_labels = np.concatenate(all_labels)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    for i in range(10):
        mask = (all_labels == i)
        ax.scatter(all_z[mask, 0], all_z[mask, 1], 
                   c=[colors[i]], label=class_names[i], 
                   alpha=0.6, s=15, edgecolors='none')
    
    ax.set_xlabel('z1', fontsize=12)
    ax.set_ylabel('z2', fontsize=12)
    ax.set_title('测试集样本在 2D 潜在空间的分布', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    x_min, x_max = all_z[:, 0].min() - 0.5, all_z[:, 0].max() + 0.5
    y_min, y_max = all_z[:, 1].min() - 0.5, all_z[:, 1].max() + 0.5
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    plt.show()
    print("潜在空间散点图完成!")


def interpolate_between_images(model: VAE, test_loader: DataLoader, 
                                img1_idx: int = 0, img2_idx: int = 1, 
                                num_steps: int = 8):
    print(f"\n生成图像插值 (从索引 {img1_idx} 到 {img2_idx})...")
    
    class_names = ['T恤/上衣', '裤子', '套头衫', '连衣裙', '外套',
                   '凉鞋', '衬衫', '运动鞋', '包', '短靴']
    
    model.eval()
    
    test_dataset = test_loader.dataset
    img1, label1 = test_dataset[img1_idx]
    img2, label2 = test_dataset[img2_idx]
    
    img1 = img1.unsqueeze(0).to(device)
    img2 = img2.unsqueeze(0).to(device)
    
    with torch.no_grad():
        mu1, _ = model.encoder(img1)
        mu2, _ = model.encoder(img2)
        
        z1 = mu1.cpu().numpy()[0]
        z2 = mu2.cpu().numpy()[0]
        
        alphas = np.linspace(0, 1, num_steps)
        interpolated_images = []
        
        for alpha in alphas:
            z_interp = alpha * z2 + (1 - alpha) * z1
            z_interp_tensor = torch.tensor([z_interp], dtype=torch.float32).to(device)
            recon = model.decoder(z_interp_tensor)
            interpolated_images.append(recon.cpu().numpy()[0, 0])
        
        img1_recon = model.decoder(mu1).cpu().numpy()[0, 0]
        img2_recon = model.decoder(mu2).cpu().numpy()[0, 0]
    
    fig, axes = plt.subplots(2, num_steps + 2, figsize=(2 * (num_steps + 2), 5))
    
    axes[0, 0].imshow(img1.cpu().numpy()[0, 0], cmap='gray')
    axes[0, 0].set_title(f'原图1\n{class_names[label1]}', fontsize=10)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img1_recon, cmap='gray')
    axes[0, 1].set_title('重构1', fontsize=10)
    axes[0, 1].axis('off')
    
    for i, img in enumerate(interpolated_images):
        axes[0, i + 2].imshow(img, cmap='gray')
        axes[0, i + 2].set_title(f'α={alphas[i]:.2f}', fontsize=9)
        axes[0, i + 2].axis('off')
    
    axes[1, 0].imshow(img2.cpu().numpy()[0, 0], cmap='gray')
    axes[1, 0].set_title(f'原图2\n{class_names[label2]}', fontsize=10)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img2_recon, cmap='gray')
    axes[1, 1].set_title('重构2', fontsize=10)
    axes[1, 1].axis('off')
    
    for i in range(num_steps):
        axes[1, i + 2].text(0.5, 0.5, f'z={alphas[i]:.2f}z1\n+{(1-alphas[i]):.2f}z2',
                            horizontalalignment='center', verticalalignment='center',
                            transform=axes[1, i + 2].transAxes, fontsize=8)
        axes[1, i + 2].axis('off')
    
    fig.suptitle(f'潜在空间插值 (z1=({z1[0]:.2f},{z1[1]:.2f}) → z2=({z2[0]:.2f},{z2[1]:.2f}))',
                 fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.show()
    print("图像插值完成!")


def main():
    print("=" * 60)
    print("变分自编码器 (VAE) - Fashion-MNIST 图像生成与可视化")
    print("=" * 60)
    print()
    
    latent_dim = 2
    epochs = 10
    batch_size = 128
    lr = 1e-3
    
    print(f"配置参数:")
    print(f"  - 潜在空间维度: {latent_dim}D")
    print(f"  - 训练轮数: {epochs}")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 学习率: {lr}")
    print()
    
    print("加载数据...")
    train_loader, test_loader = get_data_loaders(batch_size)
    print(f"训练集: {len(train_loader.dataset)} 样本")
    print(f"测试集: {len(test_loader.dataset)} 样本")
    print()
    
    model = VAE(latent_dim=latent_dim).to(device)
    print(f"模型结构:")
    print(model)
    print()
    
    model = train(model, train_loader, test_loader, epochs=epochs, lr=lr)
    
    print("\n" + "=" * 60)
    print("训练完成，开始可视化...")
    print("=" * 60)
    
    latent_space_grid(model)
    
    latent_space_scatter(model, test_loader)
    
    interpolate_between_images(model, test_loader, img1_idx=0, img2_idx=1, num_steps=8)
    
    print("\n" + "=" * 60)
    print("所有可视化任务完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
