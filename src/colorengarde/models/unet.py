"""FiLM-conditioned U-Net implementations."""

from __future__ import annotations

import torch

import torch.nn as nn

from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
segformer = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)


def group_count(channels: int, preferred: int = 8) -> int:
    for group in range(min(preferred, channels), 0, -1):
        if channels % group == 0:
            return group
    return 1


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = group_count(out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.block(tensor)


class FiLM(nn.Module):
    def __init__(self, channels: int, condition_dim: int) -> None:
        super().__init__()
        self.affine = nn.Sequential(
            nn.Linear(condition_dim, condition_dim),
            nn.ReLU(inplace=True),
            nn.Linear(condition_dim, channels * 2),
        )

    def forward(self, tensor: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.affine(condition).chunk(2, dim=1)
        return tensor * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class ConditionedUNet(nn.Module):
    def __init__(
        self,
        base_channels: int = 16,
        preference_dim: int = 7,
        expert_count: int = 5,
        condition_dim: int = 64,
    ) -> None:
        super().__init__()
        b = int(base_channels)

        self.preference_encoder = nn.Sequential(
            nn.Linear(preference_dim, condition_dim),
            nn.ReLU(inplace=True),
            nn.Linear(condition_dim, condition_dim),
        )
        self.expert_embedding = nn.Embedding(expert_count, condition_dim)
        self.condition_projection = nn.Sequential(
            nn.Linear(condition_dim * 2, condition_dim),
            nn.ReLU(inplace=True),
        )

        self.enc1 = DoubleConv(3, b)
        self.enc2 = DoubleConv(b, b * 2)
        self.enc3 = DoubleConv(b * 2, b * 4)
        self.enc4 = DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(b * 8, b * 16)

        self.film1 = FiLM(b, condition_dim)
        self.film2 = FiLM(b * 2, condition_dim)
        self.film3 = FiLM(b * 4, condition_dim)
        self.film4 = FiLM(b * 8, condition_dim)
        self.film_bottleneck = FiLM(b * 16, condition_dim)

        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, 2, 2)
        self.dec4 = DoubleConv(b * 16, b * 8)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, 2)
        self.dec3 = DoubleConv(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, 2)
        self.dec2 = DoubleConv(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, 2)
        self.dec1 = DoubleConv(b * 2, b)
        self.output_conv = nn.Conv2d(b, 3, 1)

    def forward(
        self,
        image: torch.Tensor,
        preferences: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.condition_projection(torch.cat([
            self.preference_encoder(preferences),
            self.expert_embedding(expert_ids),
        ], dim=1))

        e1 = self.film1(self.enc1(image), condition)
        e2 = self.film2(self.enc2(self.pool(e1)), condition)
        e3 = self.film3(self.enc3(self.pool(e2)), condition)
        e4 = self.film4(self.enc4(self.pool(e3)), condition)
        bottleneck = self.film_bottleneck(
            self.bottleneck(self.pool(e4)), condition
        )

        d4 = self.dec4(torch.cat([self.up4(bottleneck), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.output_conv(d1))

import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


class SemanticConditionedUNet(ConditionedUNet):
    """FiLM-conditioned U-Net with frozen SegFormer semantic features."""

    def __init__(
        self,
        base_channels: int = 16,
        preference_dim: int = 7,
        expert_count: int = 5,
        condition_dim: int = 64,
        segformer_model_name: str = (
            "nvidia/segformer-b0-finetuned-ade-512-512"
        ),
    ) -> None:
        # Build our existing U-Net first.
        super().__init__(
            base_channels=base_channels,
            preference_dim=preference_dim,
            expert_count=expert_count,
            condition_dim=condition_dim,
        )

        b = int(base_channels)

        # Load the pretrained semantic segmentation model.
        self.semantic_model = (
            SegformerForSemanticSegmentation.from_pretrained(
                segformer_model_name
            )
        )

        # Freeze every SegFormer parameter.
        self.semantic_model.requires_grad_(False)
        self.semantic_model.eval()

        num_classes = self.semantic_model.config.num_labels

        # Convert 150 semantic channels into U-Net-sized features.
        self.semantic_projection = nn.Sequential(
            nn.Conv2d(num_classes, b, kernel_size=1, bias=False),
            nn.GroupNorm(group_count(b), b),
            nn.ReLU(inplace=True),
        )

        # Combine the visual and semantic features.
        self.semantic_fusion = nn.Sequential(
            nn.Conv2d(b * 2, b, kernel_size=1, bias=False),
            nn.GroupNorm(group_count(b), b),
            nn.ReLU(inplace=True),
        )

        # ImageNet normalization used by this SegFormer checkpoint.
        self.register_buffer(
            "semantic_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "semantic_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def train(self, mode: bool = True):
        """Keep SegFormer in evaluation mode, even during U-Net training."""
        super().train(mode)
        self.semantic_model.eval()
        return self

    def get_semantic_features(
        self,
        image: torch.Tensor,
    ) -> torch.Tensor:
        """
        image: [B, 3, H, W], RGB values in [0, 1]
        returns: [B, base_channels, H, W]
        """

        # SegFormer expects its own input preprocessing.
        semantic_input = F.interpolate(
            image,
            size=(512, 512),
            mode="bilinear",
            align_corners=False,
        )

        semantic_input = (
            semantic_input - self.semantic_mean
        ) / self.semantic_std

        # No gradients are calculated for the frozen SegFormer.
        with torch.no_grad():
            outputs = self.semantic_model(
                pixel_values=semantic_input
            )

            # Convert class logits into semantic probabilities.
            semantic_probs = torch.softmax(
                outputs.logits.float(),
                dim=1,
            )

            # Resize semantic maps to the original U-Net input size.
            semantic_probs = F.interpolate(
                semantic_probs,
                size=image.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # This projection IS trainable.
        return self.semantic_projection(semantic_probs)

    def forward(
        self,
        image: torch.Tensor,
        preferences: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:

        condition = self.condition_projection(
            torch.cat([
                self.preference_encoder(preferences),
                self.expert_embedding(expert_ids),
            ], dim=1)
        )

        # Original visual features.
        visual_features = self.enc1(image)

        # Pretrained semantic features.
        semantic_features = self.get_semantic_features(image)

        # Fuse both types of information.
        fused_features = self.semantic_fusion(
            torch.cat(
                [visual_features, semantic_features],
                dim=1,
            )
        )

        e1 = self.film1(fused_features, condition)

        # The rest of the U-Net is unchanged.
        e2 = self.film2(
            self.enc2(self.pool(e1)), condition
        )

        e3 = self.film3(
            self.enc3(self.pool(e2)), condition
        )

        e4 = self.film4(
            self.enc4(self.pool(e3)), condition
        )

        bottleneck = self.film_bottleneck(
            self.bottleneck(self.pool(e4)),
            condition,
        )

        d4 = self.dec4(
            torch.cat([self.up4(bottleneck), e4], dim=1)
        )

        d3 = self.dec3(
            torch.cat([self.up3(d4), e3], dim=1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return torch.sigmoid(self.output_conv(d1))
