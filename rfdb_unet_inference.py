
import torch
import torch.nn as nn
import torch.nn.functional as F


class RFDBBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        mid = channels // 2
        self.c1 = nn.Sequential(
            nn.Conv2d(channels, mid, 3, padding=1),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.c2 = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.c3 = nn.Sequential(
            nn.Conv2d(mid, channels, 3, padding=1),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.skip = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return self.c3(self.c2(self.c1(x))) + self.skip(x)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class RFDBUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, 
                 features=[64, 128, 256, 512]):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.e1 = DoubleConv(in_ch,       features[0])
        self.e2 = DoubleConv(features[0], features[1])
        self.e3 = DoubleConv(features[1], features[2])
        self.bottleneck = nn.Sequential(
            DoubleConv(features[2], features[3]),
            RFDBBlock(features[3]))
        self.up3 = nn.ConvTranspose2d(features[3], features[2], 2, 2)
        self.d3  = nn.Sequential(
            DoubleConv(features[3], features[2]),
            RFDBBlock(features[2]))
        self.up2 = nn.ConvTranspose2d(features[2], features[1], 2, 2)
        self.d2  = nn.Sequential(
            DoubleConv(features[2], features[1]),
            RFDBBlock(features[1]))
        self.up1 = nn.ConvTranspose2d(features[1], features[0], 2, 2)
        self.d1  = DoubleConv(features[1], features[0])
        self.out = nn.Sequential(
            nn.Conv2d(features[0], out_ch, 1),
            nn.Sigmoid())

    def _pad(self, upsampled, skip):
        if upsampled.shape != skip.shape:
            upsampled = F.interpolate(
                upsampled,
                size=(skip.shape[2], skip.shape[3]),
                mode="bilinear", align_corners=False)
        return upsampled

    def forward(self, x):
        e1  = self.e1(x)
        e2  = self.e2(self.pool(e1))
        e3  = self.e3(self.pool(e2))
        b   = self.bottleneck(self.pool(e3))
        up3 = self._pad(self.up3(b),   e3)
        d3  = self.d3(torch.cat([up3,  e3], dim=1))
        up2 = self._pad(self.up2(d3),  e2)
        d2  = self.d2(torch.cat([up2,  e2], dim=1))
        up1 = self._pad(self.up1(d2),  e1)
        d1  = self.d1(torch.cat([up1,  e1], dim=1))
        return self.out(d1)


def load_model(weights_path, device=None):
    """
    Load trained RFDB-U-Net model from saved weights.
    
    Args:
        weights_path : path to .pth file 
                       (rfdb_checkpoint_140.pth or rfdb_best.pth)
        device       : torch.device — auto-detects if None
    
    Returns:
        model : loaded model ready for inference
        device: device being used
    """
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    
    model = RFDBUNet().to(device)
    model.load_state_dict(
        torch.load(weights_path, map_location=device))
    model.eval()
    print(f"Model loaded from: {weights_path}")
    print(f"Device: {device}")
    return model, device


def reconstruct(model, corrupted_bscan, device):
    """
    Run reconstruction on a single corrupted GPR B-scan.
    
    Args:
        model           : loaded RFDBUNet model
        corrupted_bscan : numpy array (H, W) normalised to [-1, 1]
        device          : torch.device
    
    Returns:
        reconstructed : numpy array (H, W)
    """
    import numpy as np
    # Add batch and channel dimensions
    x = torch.from_numpy(
        corrupted_bscan.astype("float32")
    ).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        pred = model(x)
    
    return pred.squeeze().cpu().numpy()


# ── Example usage ────────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np

    # Load model
    model, device = load_model("rfdb_checkpoint_140.pth")

    # Example: create dummy corrupted B-scan
    # Replace this with your actual preprocessed field data
    corrupted = np.random.randn(256, 256).astype("float32")
    corrupted = corrupted / np.abs(corrupted).max()  # normalise

    # Reconstruct
    result = reconstruct(model, corrupted, device)
    print(f"Input shape:  {corrupted.shape}")
    print(f"Output shape: {result.shape}")
    print(f"Output range: [{result.min():.4f}, {result.max():.4f}]")
