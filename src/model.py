"""
Siamese U-Net for bi-temporal change detection.

Architecture:
  - Dual shared-weight encoder processes T1 and T2 images
  - Feature differencing at each scale captures changes
  - U-Net decoder with skip connections reconstructs pixel-level change mask
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv2d => BatchNorm => ReLU) × 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class DownBlock(nn.Module):
    """Downsampling: MaxPool → DoubleConv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.pool_conv(x)


class UpBlock(nn.Module):
    """Upsampling: ConvTranspose2d → Concatenate skip → DoubleConv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        # After concatenation with skip connection, channels = in_channels // 2 + out_channels
        self.conv = DoubleConv(in_channels // 2 + out_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatches due to odd dimensions
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                       diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SiameseUNet(nn.Module):
    """
    Siamese U-Net for bi-temporal satellite image change detection.

    Takes two images (T1: before, T2: after) and outputs a binary
    change mask highlighting deforestation/land-use changes.

    Args:
        in_channels: Number of input channels per image (3 for RGB)
        out_channels: Number of output classes (1 for binary change)
        features: List of feature channels for each encoder level
    """

    def __init__(self, in_channels=3, out_channels=1, features=None):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        # ========== Shared Encoder ==========
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = DownBlock(features[0], features[1])
        self.down2 = DownBlock(features[1], features[2])
        self.down3 = DownBlock(features[2], features[3])

        # ========== Bridge ==========
        # Takes absolute difference of deepest encoder features
        self.bridge = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(features[3], features[3] * 2),
        )

        # ========== Decoder ==========
        # Each level receives upsampled features + difference skip connection
        self.up1 = UpBlock(features[3] * 2, features[3])
        self.up2 = UpBlock(features[3], features[2])
        self.up3 = UpBlock(features[2], features[1])
        self.up4 = UpBlock(features[1], features[0])

        # ========== Output Head ==========
        self.outc = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def encode(self, x):
        """Run shared encoder on a single input image."""
        x1 = self.inc(x)       # [B, 64,  H,   W]
        x2 = self.down1(x1)    # [B, 128, H/2, W/2]
        x3 = self.down2(x2)    # [B, 256, H/4, W/4]
        x4 = self.down3(x3)    # [B, 512, H/8, W/8]
        return x1, x2, x3, x4

    def forward(self, t1, t2):
        """
        Forward pass for change detection.

        Args:
            t1: Tensor [B, C, H, W] — before image
            t2: Tensor [B, C, H, W] — after image

        Returns:
            Tensor [B, 1, H, W] — change probability map (0 = no change, 1 = change)
        """
        # Encode both temporal images with shared weights
        t1_features = self.encode(t1)  # (x1, x2, x3, x4)
        t2_features = self.encode(t2)

        # Compute absolute differences at each scale
        diff1 = torch.abs(t1_features[0] - t2_features[0])  # [B, 64,  H,   W]
        diff2 = torch.abs(t1_features[1] - t2_features[1])  # [B, 128, H/2, W/2]
        diff3 = torch.abs(t1_features[2] - t2_features[2])  # [B, 256, H/4, W/4]
        diff4 = torch.abs(t1_features[3] - t2_features[3])  # [B, 512, H/8, W/8]

        # Bridge: deepest difference features
        bridge = self.bridge(diff4)  # [B, 1024, H/16, W/16]

        # Decoder with difference skip connections
        d1 = self.up1(bridge, diff4)  # [B, 512, H/8,  W/8]
        d2 = self.up2(d1, diff3)      # [B, 256, H/4,  W/4]
        d3 = self.up3(d2, diff2)      # [B, 128, H/2,  W/2]
        d4 = self.up4(d3, diff1)      # [B, 64,  H,    W]

        # Output: sigmoid activation for probability map
        out = torch.sigmoid(self.outc(d4))  # [B, 1, H, W]
        return out


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Quick model test
    model = SiameseUNet(in_channels=3, out_channels=1)
    total, trainable = count_parameters(model)
    print(f"Model: SiameseUNet")
    print(f"  Total parameters:     {total:,}")
    print(f"  Trainable parameters: {trainable:,}")

    # Test forward pass
    t1 = torch.randn(2, 3, 256, 256)
    t2 = torch.randn(2, 3, 256, 256)
    out = model(t1, t2)
    print(f"  Input shape:  {t1.shape}")
    print(f"  Output shape: {out.shape}")
    print(f"  Output range: [{out.min().item():.4f}, {out.max().item():.4f}]")
