"""
=============================================================================
  U-Net++ Network Architecture for GPR Data Reconstruction
=============================================================================
  Reference:
    Zhou et al., "UNet++: A Nested U-Net Architecture for Medical Image
    Segmentation", DLMIA 2018.  Adapted here for GPR B-scan reconstruction
    with Squeeze-and-Excitation (SE) attention, dense skip connections,
    and multi-scale feature fusion.

  Key design choices
  ------------------
  * Nested dense skip connections  – every decoder node aggregates features
    from ALL previous same-resolution encoder/decoder nodes, enabling rich
    multi-scale feature fusion without information loss.
  * SE attention blocks            – channel-wise adaptive recalibration at
    every convolutional block; suppresses noise-related channels and
    emphasises reflector-related channels.
  * Deep supervision               – optional auxiliary outputs at every
    decoder depth; trains multi-scale representations and acts as a
    regulariser.
  * Prunable at inference          – set `deep_supervision=False` to use
    only the finest-scale decoder path (faster inference, same quality).

  Tensor convention:  (B, C, H, W)
    B = batch size
    C = channels
    H = GPR trace length  (depth / time samples)
    W = number of traces  (horizontal distance)
=============================================================================
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
#  1.  Squeeze-and-Excitation Block
# ─────────────────────────────────────────────────────────────────────────────

class SEBlock(nn.Module):
    """
    Channel-wise feature recalibration (Hu et al., 2018).

    Pipeline:
        x  ──► Global Avg Pool  ──► FC (reduce)  ──► ReLU
           ──► FC (expand)       ──► Sigmoid      ──► channel-wise scale  ──► out

    Args:
        channels   : number of input/output channels
        reduction  : bottleneck ratio for the two FC layers  (default 16)
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)          # keep at least 4 units
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)          # (B, C)
        w = self.fc(w).view(b, c, 1, 1)      # (B, C, 1, 1)
        return x * w                          # broadcast scale


# ─────────────────────────────────────────────────────────────────────────────
#  2.  Basic Convolutional Block
# ─────────────────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """
    Two consecutive  Conv → BN → ReLU  layers followed by an SE block.

    The double-convolution (same as the original U-Net) gives the network
    sufficient capacity to model local GPR patterns before any skip
    connection is applied.

    Args:
        in_ch      : input channels
        out_ch     : output channels
        se_reduction: reduction ratio for SE block (0 disables SE)
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()

        self.conv = nn.Sequential(
            # ── first conv ──────────────────────────────────────────────────
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            # ── second conv ─────────────────────────────────────────────────
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        self.se = SEBlock(out_ch, reduction=se_reduction) if se_reduction > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.conv(x))


# ─────────────────────────────────────────────────────────────────────────────
#  3.  Encoder (downsampling arm)
# ─────────────────────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    """
    Standard U-Net encoder: repeated  ConvBlock → MaxPool.

    Returns a list of feature maps at every resolution level
    (including the bottleneck) so the dense skip paths can
    access any level independently.

    Args:
        in_channels  : channels of the raw GPR input  (typically 1)
        base_filters : feature channels at the first level
        depth        : number of downsampling steps
        se_reduction : SE reduction ratio
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_filters: int = 64,
        depth: int = 4,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        self.depth = depth

        self.blocks = nn.ModuleList()
        self.pools  = nn.ModuleList()

        ch_in = in_channels
        for i in range(depth):
            ch_out = base_filters * (2 ** i)
            self.blocks.append(ConvBlock(ch_in, ch_out, se_reduction))
            self.pools.append(nn.MaxPool2d(2, 2))
            ch_in = ch_out

        # bottleneck (no pool after this)
        self.bottleneck = ConvBlock(ch_in, ch_in * 2, se_reduction)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Returns:
            feats : list of length (depth + 1)
                    feats[i]    – encoder feature map at scale i
                    feats[depth]– bottleneck feature map
        """
        feats = []
        for block, pool in zip(self.blocks, self.pools):
            x = block(x)
            feats.append(x)
            x = pool(x)
        feats.append(self.bottleneck(x))
        return feats


# ─────────────────────────────────────────────────────────────────────────────
#  4.  Dense Skip Node  (the core of U-Net++)
# ─────────────────────────────────────────────────────────────────────────────

class DenseSkipNode(nn.Module):
    """
    A single node  X^{i,j}  in the U-Net++ dense skip grid.

    Receives:
      • the encoder feature at  (i, 0)
      • all previous dense-skip outputs at the same resolution  (i, 1..j-1)
      • the upsampled feature from the node one level deeper   (i+1, j-1)

    Concatenates all inputs along the channel axis, then applies a ConvBlock.

    Args:
        encoder_ch    : channels from the encoder at this resolution level
        skip_ch       : channels produced by each earlier skip node (same for all)
        deeper_ch     : channels coming up from the deeper level
        out_ch        : output channels of this node
        se_reduction  : SE reduction ratio
    """

    def __init__(
        self,
        encoder_ch: int,
        skip_ch: int,
        deeper_ch: int,
        out_ch: int,
        num_prev_skips: int,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        total_in = encoder_ch + skip_ch * num_prev_skips + deeper_ch
        self.conv   = ConvBlock(total_in, out_ch, se_reduction)
        self.upsamp = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

    def forward(
        self,
        encoder_feat: torch.Tensor,
        prev_skips: List[torch.Tensor],
        deeper_feat: torch.Tensor,
    ) -> torch.Tensor:
        up = self.upsamp(deeper_feat)
        parts = [encoder_feat] + prev_skips + [up]
        return self.conv(torch.cat(parts, dim=1))


# ─────────────────────────────────────────────────────────────────────────────
#  5.  U-Net++ Decoder  (nested dense skip grid)
# ─────────────────────────────────────────────────────────────────────────────

class UNetPPDecoder(nn.Module):
    """
    Builds the full  (depth × depth)  dense skip connection grid.

    Node naming follows Zhou et al.:
        X^{i,j}  where i = encoder level (0 = shallowest)
                       j = dense column  (0 = encoder output)

    The grid is filled column by column, j = 1, 2, …, depth.
    At each column j the node at row i can see:
        X^{i,0}          – original encoder feature
        X^{i,1..j-1}     – all previous dense nodes at the same level
        X^{i+1, j-1}↑   – upsampled feature from the node below

    Args:
        base_filters  : same value used in Encoder
        depth         : same value used in Encoder
        se_reduction  : SE reduction ratio
        deep_supervision : if True, produce one output per column j
    """

    def __init__(
        self,
        base_filters: int = 64,
        depth: int = 4,
        se_reduction: int = 16,
        deep_supervision: bool = True,
    ) -> None:
        super().__init__()
        self.depth            = depth
        self.deep_supervision = deep_supervision

        # ── channel bookkeeping ──────────────────────────────────────────────
        # encoder level i  → base_filters * 2^i channels
        # bottleneck        → base_filters * 2^depth channels
        # every skip node   → base_filters * 2^i channels (same as encoder level)
        enc_chs = [base_filters * (2 ** i) for i in range(depth)]
        bot_ch  = base_filters * (2 ** depth)

        # nodes[i][j-1]  stores the DenseSkipNode for X^{i,j}  (j ≥ 1)
        self.nodes: nn.ModuleList = nn.ModuleList()
        for i in range(depth):
            row = nn.ModuleList()
            for j in range(1, depth + 1 - i):
                # deeper level is i+1; for j=1 that's the encoder/bottleneck
                deeper_ch = enc_chs[i + 1] if i + 1 < depth else bot_ch
                row.append(
                    DenseSkipNode(
                        encoder_ch    = enc_chs[i],
                        skip_ch       = enc_chs[i],
                        deeper_ch     = deeper_ch,
                        out_ch        = enc_chs[i],
                        num_prev_skips= j - 1,
                        se_reduction  = se_reduction,
                    )
                )
            self.nodes.append(row)

    def forward(
        self,
        encoder_feats: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        """
        Args:
            encoder_feats : output of Encoder.forward()
                            list of length (depth + 1);
                            last element is the bottleneck.

        Returns:
            outputs : list of feature maps
                      len == depth  if deep_supervision
                      len == 1      otherwise  (finest scale only)
        """
        depth = self.depth
        # dense_cache[i][j]  stores X^{i,j}   (j=0 → encoder feature)
        dense_cache: List[List[torch.Tensor]] = [
            [encoder_feats[i]] for i in range(depth)
        ]

        # fill column by column
        for j in range(1, depth + 1):
            for i in range(depth - j + 1):
                node       = self.nodes[i][j - 1]
                deeper_idx = i + 1
                # deeper feature at column j-1
                if deeper_idx < depth:
                    deeper_feat = dense_cache[deeper_idx][j - 1]
                else:
                    # bottom of grid  →  use bottleneck
                    deeper_feat = encoder_feats[depth]

                prev_skips = dense_cache[i][1:]          # X^{i,1..j-1}
                new_feat   = node(
                    encoder_feat = dense_cache[i][0],
                    prev_skips   = prev_skips,
                    deeper_feat  = deeper_feat,
                )
                dense_cache[i].append(new_feat)

        if self.deep_supervision:
            # collect the last (finest-scale) feature from every column
            outputs = [dense_cache[0][j] for j in range(1, depth + 1)]
        else:
            outputs = [dense_cache[0][-1]]

        return outputs


# ─────────────────────────────────────────────────────────────────────────────
#  6.  Full U-Net++ Model
# ─────────────────────────────────────────────────────────────────────────────

class UNetPlusPlus(nn.Module):
    """
    U-Net++ for GPR B-scan reconstruction.

    Architecture overview
    ---------------------
    Input GPR B-scan  (B, 1, H, W)
          │
          ▼
    ┌─────────────────────────────────────────────────────────┐
    │  Encoder  (depth levels of ConvBlock + MaxPool)         │
    │  → bottleneck ConvBlock                                 │
    └─────────────────────────────────────────────────────────┘
          │  encoder feature maps at all scales
          ▼
    ┌─────────────────────────────────────────────────────────┐
    │  U-Net++ Decoder  (nested dense skip grid)              │
    │  each node: concat(encoder, prev_skips, upsamp) → Conv  │
    └─────────────────────────────────────────────────────────┘
          │  one or more decoder feature maps
          ▼
    ┌─────────────────────────────────────────────────────────┐
    │  1×1 Conv heads  →  reconstructed GPR B-scan            │
    └─────────────────────────────────────────────────────────┘

    Args:
        in_channels      : input channels  (1 for single-channel B-scan)
        out_channels     : output channels (1 for reconstructed B-scan)
        base_filters     : feature channels at the shallowest encoder level
        depth            : number of encoder downsampling levels
        se_reduction     : SE block channel reduction ratio  (0 to disable)
        deep_supervision : produce auxiliary outputs at each decoder column
    """

    def __init__(
        self,
        in_channels:      int  = 1,
        out_channels:     int  = 1,
        base_filters:     int  = 64,
        depth:            int  = 4,
        se_reduction:     int  = 16,
        deep_supervision: bool = True,
    ) -> None:
        super().__init__()

        self.deep_supervision = deep_supervision
        self.depth = depth

        self.encoder = Encoder(
            in_channels  = in_channels,
            base_filters = base_filters,
            depth        = depth,
            se_reduction = se_reduction,
        )

        self.decoder = UNetPPDecoder(
            base_filters     = base_filters,
            depth            = depth,
            se_reduction     = se_reduction,
            deep_supervision = deep_supervision,
        )

        # 1×1 output heads (one per decoder output)
        num_heads = depth if deep_supervision else 1
        self.heads = nn.ModuleList([
            nn.Conv2d(base_filters, out_channels, kernel_size=1)
            for _ in range(num_heads)
        ])

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor | List[torch.Tensor]:
        """
        Args:
            x : (B, in_channels, H, W)  raw / corrupted GPR B-scan

        Returns:
            deep_supervision=True  → list of  depth  reconstructed B-scans
                                     (coarsest → finest); average them at
                                     inference or use the last one.
            deep_supervision=False → single reconstructed B-scan  (B, C, H, W)
        """
        enc_feats = self.encoder(x)
        dec_feats = self.decoder(enc_feats)

        outputs = [head(feat) for head, feat in zip(self.heads, dec_feats)]

        if self.deep_supervision:
            return outputs                # list  [coarse … fine]
        return outputs[0]                  # single tensor


# ─────────────────────────────────────────────────────────────────────────────
#  7.  Loss Functions
# ─────────────────────────────────────────────────────────────────────────────

class ReconstructionLoss(nn.Module):
    """
    Combined loss for GPR reconstruction:
        L = λ_mae · MAE  +  λ_mse · MSE  +  λ_ssim · (1 − SSIM)

    MAE  – preserves overall amplitude level, robust to outliers.
    MSE  – penalises large residuals; sharpens strong reflectors.
    SSIM – structural similarity; preserves spatial continuity of reflectors.

    For deep supervision the loss is averaged across all decoder outputs.

    Args:
        lambda_mae  : weight for MAE term
        lambda_mse  : weight for MSE term
        lambda_ssim : weight for SSIM term
        window_size : SSIM Gaussian window size
    """

    def __init__(
        self,
        lambda_mae:  float = 1.0,
        lambda_mse:  float = 0.5,
        lambda_ssim: float = 0.1,
        window_size: int   = 11,
    ) -> None:
        super().__init__()
        self.lambda_mae  = lambda_mae
        self.lambda_mse  = lambda_mse
        self.lambda_ssim = lambda_ssim
        self.window_size = window_size
        self._register_ssim_window(window_size)

    def _register_ssim_window(self, size: int) -> None:
        sigma  = 1.5
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g      = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g      = g / g.sum()
        window = g.unsqueeze(0) * g.unsqueeze(1)     # (size, size)
        window = window.unsqueeze(0).unsqueeze(0)    # (1, 1, size, size)
        self.register_buffer("ssim_window", window)

    # noinspection PyUnresolvedReferences
    def _ssim(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        w = self.ssim_window.to(pred.device)
        pad = self.window_size // 2

        mu1    = F.conv2d(pred,   w, padding=pad, groups=1)
        mu2    = F.conv2d(target, w, padding=pad, groups=1)
        mu1_sq = mu1 ** 2;  mu2_sq = mu2 ** 2;  mu12 = mu1 * mu2

        sig1_sq = F.conv2d(pred   ** 2, w, padding=pad, groups=1) - mu1_sq
        sig2_sq = F.conv2d(target ** 2, w, padding=pad, groups=1) - mu2_sq
        sig12   = F.conv2d(pred * target, w, padding=pad, groups=1) - mu12

        num  = (2 * mu12 + C1) * (2 * sig12 + C2)
        den  = (mu1_sq + mu2_sq + C1) * (sig1_sq + sig2_sq + C2)
        return (num / den).mean()

    def forward(
        self,
        pred:   torch.Tensor | List[torch.Tensor],
        target: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(pred, list):
            # deep supervision: average loss across all outputs
            losses = torch.stack([self._single(p, target) for p in pred])
            return losses.mean()
        return self._single(pred, target)

    def _single(
        self,
        pred:   torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        mae  = F.l1_loss(pred, target)
        mse  = F.mse_loss(pred, target)
        ssim = 1.0 - self._ssim(pred, target)
        return (
            self.lambda_mae  * mae  +
            self.lambda_mse  * mse  +
            self.lambda_ssim * ssim
        )


# ─────────────────────────────────────────────────────────────────────────────
#  8.  Metrics
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean Absolute Error (primary GPR reconstruction metric)."""
    return F.l1_loss(pred, target).item()


@torch.no_grad()
def compute_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio in dB."""
    mse = F.mse_loss(pred, target).item()
    return 10.0 * math.log10(data_range ** 2 / (mse + 1e-8))


@torch.no_grad()
def compute_snr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Signal-to-Noise Ratio in dB."""
    signal_power = (target ** 2).mean().item()
    noise_power  = ((pred - target) ** 2).mean().item()
    return 10.0 * math.log10(signal_power / (noise_power + 1e-8))


# ─────────────────────────────────────────────────────────────────────────────
#  9.  Weight Initialisation
# ─────────────────────────────────────────────────────────────────────────────

def init_weights(model: nn.Module) -> None:
    """
    Kaiming He initialisation for Conv layers (suited for ReLU networks).
    BatchNorm layers are initialised to identity (weight=1, bias=0).
    """
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ─────────────────────────────────────────────────────────────────────────────
#  10.  Training Loop  (minimal reference implementation)
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model:      UNetPlusPlus,
    loader:     torch.utils.data.DataLoader,
    optimizer:  torch.optim.Optimizer,
    criterion:  ReconstructionLoss,
    device:     torch.device,
    scaler:     Optional[torch.cuda.amp.GradScaler] = None,
) -> dict:
    """
    Runs one full training epoch.

    Args:
        model      : UNetPlusPlus instance
        loader     : DataLoader yielding (corrupted_bscan, target_bscan)
        optimizer  : any PyTorch optimizer
        criterion  : ReconstructionLoss instance
        device     : torch.device
        scaler     : GradScaler for mixed-precision training (optional)

    Returns:
        dict with 'loss', 'mae', 'psnr' averaged over the epoch.
    """
    model.train()
    total_loss = total_mae = total_psnr = 0.0

    for corrupted, target in loader:
        corrupted = corrupted.to(device, non_blocking=True)
        target    = target.to(device,    non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred = model(corrupted)
                loss = criterion(pred, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(corrupted)
            loss = criterion(pred, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # use the finest-scale output for metrics
        out = pred[-1] if isinstance(pred, list) else pred
        with torch.no_grad():
            total_loss += loss.item()
            total_mae  += compute_mae(out, target)
            total_psnr += compute_psnr(out, target)

    n = len(loader)
    return {
        "loss": total_loss / n,
        "mae":  total_mae  / n,
        "psnr": total_psnr / n,
    }


@torch.no_grad()
def evaluate(
    model:     UNetPlusPlus,
    loader:    torch.utils.data.DataLoader,
    criterion: ReconstructionLoss,
    device:    torch.device,
) -> dict:
    """Evaluation loop – no gradients, no augmentation."""
    model.eval()
    total_loss = total_mae = total_psnr = total_snr = 0.0

    for corrupted, target in loader:
        corrupted = corrupted.to(device, non_blocking=True)
        target    = target.to(device,    non_blocking=True)

        pred = model(corrupted)
        loss = criterion(pred, target)

        out = pred[-1] if isinstance(pred, list) else pred
        total_loss += loss.item()
        total_mae  += compute_mae(out, target)
        total_psnr += compute_psnr(out, target)
        total_snr  += compute_snr(out, target)

    n = len(loader)
    return {
        "loss": total_loss / n,
        "mae":  total_mae  / n,
        "psnr": total_psnr / n,
        "snr":  total_snr  / n,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  11.  Model Summary & Quick Smoke Test
# ─────────────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: UNetPlusPlus, input_size: tuple = (1, 1, 256, 256)) -> None:
    """Print parameter count and output shape(s)."""
    device = next(model.parameters()).device
    x      = torch.randn(*input_size, device=device)

    model.eval()
    with torch.no_grad():
        out = model(x)

    print("=" * 60)
    print("  U-Net++ GPR Reconstruction Model")
    print("=" * 60)
    print(f"  Input  shape  : {tuple(x.shape)}")
    if isinstance(out, list):
        for i, o in enumerate(out):
            print(f"  Output [{i}] shape : {tuple(o.shape)}  (decoder col {i+1})")
    else:
        print(f"  Output shape  : {tuple(out.shape)}")
    print(f"  Parameters    : {count_parameters(model):,}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
#  12.  Entry Point / Demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── build model ─────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNetPlusPlus(
        in_channels      = 1,       # single-channel GPR B-scan
        out_channels     = 1,       # reconstructed B-scan
        base_filters     = 64,      # feature channels at the first encoder level
        depth            = 4,       # 4 downsampling levels
        se_reduction     = 16,      # SE bottleneck ratio
        deep_supervision = True,    # auxiliary outputs at every decoder column
    ).to(device)

    init_weights(model)

    # ── summary ─────────────────────────────────────────────────────────────
    #   typical GPR B-scan: 256 time samples × 256 traces
    model_summary(model, input_size=(2, 1, 256, 256))

    # ── loss & optimiser ────────────────────────────────────────────────────
    criterion = ReconstructionLoss(
        lambda_mae  = 1.0,
        lambda_mse  = 0.5,
        lambda_ssim = 0.1,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = 1e-4,
        weight_decay = 1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=100, eta_min=1e-6
    )

    # ── single forward / backward pass (smoke test) ─────────────────────────
    corrupted_bscan = torch.randn(2, 1, 256, 256, device=device)   # missing traces
    target_bscan    = torch.randn(2, 1, 256, 256, device=device)   # ground truth

    pred   = model(corrupted_bscan)
    loss   = criterion(pred, target_bscan)
    loss.backward()

    # finest-scale output for metrics
    finest = pred[-1] if isinstance(pred, list) else pred
    print(f"\n  Smoke test")
    print(f"  Loss : {loss.item():.4f}")
    print(f"  MAE  : {compute_mae(finest.detach(), target_bscan):.4f}")
    print(f"  PSNR : {compute_psnr(finest.detach(), target_bscan):.2f} dB")
    print(f"  SNR  : {compute_snr(finest.detach(), target_bscan):.2f} dB")
    print()
    print("  Model ready for training. Pass your DataLoader to train_one_epoch().")
