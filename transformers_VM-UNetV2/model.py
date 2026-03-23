"""
VM-UNetV2 Model Implementation using Hugging Face Mamba
Based on: https://github.com/huggingface/transformers/blob/main/src/transformers/models/mamba/

Features:
- Complete 4-direction SS2D scanning
- VSSLayer_up and PatchExpand2D for decoder
- Integration with mamba_ssm library
- Pretrained weight loading functionality
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from typing import Optional, List, Dict, Tuple
import os

from .config import VMUNetV2Config, get_vmamba_small_config, get_vmamba_tiny_config, get_vmamba_base_config
from .vmamba_local import (
    VSSLayer, VSSLayer_up, PatchExpand2D, PatchMerging2D,
    SS2D, SS2D_FourDirection, VSSBlock,
    MAMBA_SSM_AVAILABLE, SELECTIVE_SCAN_AVAILABLE
)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class SDI(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(channel, channel, kernel_size=3, stride=1, padding=1) for _ in range(4)])

    def forward(self, xs, anchor):
        ans = torch.ones_like(anchor)
        target_size = anchor.shape[-1]

        for i, x in enumerate(xs):
            if x.shape[-1] > target_size:
                x = F.adaptive_avg_pool2d(x, (target_size, target_size))
            elif x.shape[-1] < target_size:
                x = F.interpolate(x, size=(target_size, target_size),
                                  mode='bilinear', align_corners=True)
            ans = ans * self.convs[i](x)

        return ans


class PatchEmbed2D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class MambaEncoderStage(nn.Module):
    """Single encoder stage using Mamba blocks"""
    
    def __init__(
        self,
        hidden_dim: int,
        depth: int,
        d_state: int = 16,
        expand: int = 2,
        drop_path_rate: float = 0.0,
        use_checkpoint: bool = False,
        scan_type: str = "four_direction",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        
        self.vss_layer = VSSLayer(
            dim=hidden_dim,
            depth=depth,
            d_state=d_state,
            expand=expand,
            drop_path=drop_path_rate,
            use_checkpoint=use_checkpoint,
            scan_type=scan_type,
        )
        
    def forward(self, x):
        return self.vss_layer(x)


class MambaEncoder(nn.Module):
    """Mamba-based encoder for VM-UNetV2"""
    
    def __init__(
        self,
        in_chans: int = 3,
        hidden_size: int = 96,
        depths: List[int] = [2, 2, 9, 2],
        d_state: int = 16,
        expand: int = 2,
        drop_path_rate: float = 0.2,
        patch_size: int = 4,
        scan_type: str = "four_direction",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.depths = depths
        self.num_layers = len(depths)
        self.scan_type = scan_type
        
        dims = [hidden_size * (2 ** i) for i in range(self.num_layers)]
        self.dims = dims
        
        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=dims[0],
            norm_layer=nn.LayerNorm
        )
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = MambaEncoderStage(
                hidden_dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=d_state,
                expand=expand,
                drop_path_rate=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                scan_type=scan_type,
            )
            self.layers.append(layer)
            
        if self.num_layers > 1:
            self.downsample = nn.ModuleList([
                PatchMerging2D(dim=dims[i], norm_layer=nn.LayerNorm)
                for i in range(self.num_layers - 1)
            ])
        else:
            self.downsample = None
    
    def forward(self, x):
        skip_connections = []
        
        x = self.patch_embed(x)
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            skip_connections.append(x)
            
            if self.downsample is not None and i < self.num_layers - 1:
                x = self.downsample[i](x)
        
        return x, skip_connections


class MambaDecoderStage(nn.Module):
    """Single decoder stage using VSSLayer_up"""
    
    def __init__(
        self,
        hidden_dim: int,
        depth: int,
        d_state: int = 16,
        expand: int = 2,
        drop_path_rate: float = 0.0,
        use_checkpoint: bool = False,
        scan_type: str = "four_direction",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        
        self.vss_layer_up = VSSLayer_up(
            dim=hidden_dim,
            depth=depth,
            d_state=d_state,
            expand=expand,
            drop_path=drop_path_rate,
            use_checkpoint=use_checkpoint,
            scan_type=scan_type,
            upsample=PatchExpand2D,
        )
        
    def forward(self, x):
        return self.vss_layer_up(x)


class VMUNetV2(nn.Module):
    """
    VM-UNetV2: Vision Mamba UNet V2
    Based on Hugging Face Mamba architecture
    
    Features:
    - Complete 4-direction SS2D scanning
    - VSSLayer_up and PatchExpand2D for decoder
    - Integration with mamba_ssm library (if available)
    - Pretrained weight loading functionality
    
    Args:
        config: VMUNetV2Config object
        load_ckpt_path: Path to pretrained checkpoint (optional)
        scan_type: "four_direction" for full 4-direction scanning, "default" for single direction
    """
    
    def __init__(
        self,
        config: Optional[VMUNetV2Config] = None,
        input_channels: int = 3,
        num_classes: int = 1,
        depths: List[int] = [2, 2, 9, 2],
        drop_path_rate: float = 0.2,
        load_ckpt_path: str = None,
        deep_supervision: bool = True,
        scan_type: str = "four_direction",
    ):
        super().__init__()
        
        if config is None:
            config = get_vmamba_small_config()
        
        self.config = config
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        self.scan_type = scan_type
        
        hidden_size = config.hidden_size if hasattr(config, 'hidden_size') else 96
        d_state = config.state_size if hasattr(config, 'state_size') else 16
        expand = config.expand if hasattr(config, 'expand') else 2
        mid_channel = config.mid_channel if hasattr(config, 'mid_channel') else 48
        
        self.encoder = MambaEncoder(
            in_chans=input_channels,
            hidden_size=hidden_size,
            depths=depths,
            d_state=d_state,
            expand=expand,
            drop_path_rate=drop_path_rate,
            scan_type=scan_type,
        )
        
        dims = self.encoder.dims
        
        self.ca_1 = ChannelAttention(2 * mid_channel)
        self.sa_1 = SpatialAttention()
        self.ca_2 = ChannelAttention(4 * mid_channel)
        self.sa_2 = SpatialAttention()
        self.ca_3 = ChannelAttention(8 * mid_channel)
        self.sa_3 = SpatialAttention()
        self.ca_4 = ChannelAttention(16 * mid_channel)
        self.sa_4 = SpatialAttention()
        
        self.Translayer_1 = BasicConv2d(2 * mid_channel, mid_channel, 1)
        self.Translayer_2 = BasicConv2d(4 * mid_channel, mid_channel, 1)
        self.Translayer_3 = BasicConv2d(8 * mid_channel, mid_channel, 1)
        self.Translayer_4 = BasicConv2d(16 * mid_channel, mid_channel, 1)
        
        self.sdi_1 = SDI(mid_channel)
        self.sdi_2 = SDI(mid_channel)
        self.sdi_3 = SDI(mid_channel)
        self.sdi_4 = SDI(mid_channel)
        
        self.seg_outs = nn.ModuleList([
            nn.Conv2d(mid_channel, num_classes, 1, 1) for _ in range(4)
        ])
        
        self.deconv2 = nn.ConvTranspose2d(mid_channel, mid_channel, kernel_size=4, stride=2, padding=1, bias=False)
        self.deconv3 = nn.ConvTranspose2d(mid_channel, mid_channel, kernel_size=4, stride=2, padding=1, bias=False)
        self.deconv4 = nn.ConvTranspose2d(mid_channel, mid_channel, kernel_size=4, stride=2, padding=1, bias=False)
        self.deconv5 = nn.ConvTranspose2d(mid_channel, mid_channel, kernel_size=4, stride=2, padding=1, bias=False)
        self.deconv6 = nn.ConvTranspose2d(1, 1, 3, stride=2, padding=1, output_padding=1)
        
        if load_ckpt_path is not None:
            self.load_pretrained(load_ckpt_path)
    
    def load_pretrained(self, checkpoint_path: str, strict: bool = True) -> None:
        """
        Load pretrained weights from checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file (.pth, .pt, .ckpt)
            strict: Whether to strictly enforce that the keys in checkpoint
                    match the keys returned by this model's state_dict()
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        
        print(f"Loading pretrained weights from: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'checkpoint' in checkpoint:
            state_dict = checkpoint['checkpoint']
        else:
            state_dict = checkpoint
        
        if isinstance(state_dict, dict) and 'encoder' in state_dict:
            encoder_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('encoder.'):
                    encoder_state_dict[k[8:]] = v
            state_dict = encoder_state_dict
        
        self.load_state_dict(state_dict, strict=strict)
        print("Pretrained weights loaded successfully!")
    
    def load_from_pretrained(self, pretrained_path: str, map_location: str = 'cpu') -> None:
        """
        Load pretrained weights (alias for load_pretrained)
        
        Args:
            pretrained_path: Path to pretrained checkpoint
            map_location: Device to load the checkpoint to
        """
        self.load_pretrained(pretrained_path)
    
    @staticmethod
    def from_pretrained(pretrained_path: str, **kwargs) -> 'VMUNetV2':
        """
        Create a VMUNetV2 model with pretrained weights
        
        Args:
            pretrained_path: Path to pretrained checkpoint
            **kwargs: Additional arguments for VMUNetV2 initialization
        
        Returns:
            VMUNetV2 model with pretrained weights loaded
        """
        model = VMUNetV2(**kwargs)
        model.load_pretrained(pretrained_path)
        return model
    
    def forward(self, x):
        seg_outs = []
        
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        f, skip_list = self.encoder(x)
        
        f1 = skip_list[0].permute(0, 3, 1, 2)
        f2 = skip_list[1].permute(0, 3, 1, 2)
        f3 = skip_list[2].permute(0, 3, 1, 2)
        f4 = skip_list[3].permute(0, 3, 1, 2)
        
        f1 = self.ca_1(f1) * f1
        f1 = self.sa_1(f1) * f1
        f1 = self.Translayer_1(f1)
        
        f2 = self.ca_2(f2) * f2
        f2 = self.sa_2(f2) * f2
        f2 = self.Translayer_2(f2)
        
        f3 = self.ca_3(f3) * f3
        f3 = self.sa_3(f3) * f3
        f3 = self.Translayer_3(f3)
        
        f4 = self.ca_4(f4) * f4
        f4 = self.sa_4(f4) * f4
        f4 = self.Translayer_4(f4)
        
        f41 = self.sdi_4([f1, f2, f3, f4], f4)
        f31 = self.sdi_3([f1, f2, f3, f4], f3)
        f21 = self.sdi_2([f1, f2, f3, f4], f2)
        f11 = self.sdi_1([f1, f2, f3, f4], f1)
        
        seg_outs.append(self.seg_outs[0](f41))
        
        y = self.deconv2(f41) + f31
        seg_outs.append(self.seg_outs[1](y))
        
        y = self.deconv3(y) + f21
        seg_outs.append(self.seg_outs[2](y))
        
        y = self.deconv4(y) + f11
        seg_outs.append(self.seg_outs[3](y))
        
        for i, o in enumerate(seg_outs):
            seg_outs[i] = F.interpolate(o, scale_factor=4, mode='bilinear')
        
        if self.deep_supervision:
            temp = seg_outs[::-1]
            out_0 = temp[0]
            out_1 = temp[1]
            out_1 = self.deconv6(out_1)
            return torch.sigmoid(out_0 + out_1)
        else:
            if self.num_classes == 1:
                return torch.sigmoid(seg_outs[-1])
            else:
                return seg_outs[-1]
    
    def get_config(self) -> VMUNetV2Config:
        """Get model configuration"""
        return self.config


def vm_unet_v2_small(
    input_channels: int = 3,
    num_classes: int = 1,
    deep_supervision: bool = True,
    scan_type: str = "four_direction",
    **kwargs
):
    """VM-UNetV2 Small model"""
    config = get_vmamba_small_config()
    config.input_channels = input_channels
    config.num_classes = num_classes
    config.deep_supervision = deep_supervision
    return VMUNetV2(config=config, scan_type=scan_type, **kwargs)


def vm_unet_v2_tiny(
    input_channels: int = 3,
    num_classes: int = 1,
    deep_supervision: bool = True,
    scan_type: str = "four_direction",
    **kwargs
):
    """VM-UNetV2 Tiny model"""
    config = get_vmamba_tiny_config()
    config.input_channels = input_channels
    config.num_classes = num_classes
    config.deep_supervision = deep_supervision
    return VMUNetV2(config=config, scan_type=scan_type, **kwargs)


def vm_unet_v2_base(
    input_channels: int = 3,
    num_classes: int = 1,
    deep_supervision: bool = True,
    scan_type: str = "four_direction",
    **kwargs
):
    """VM-UNetV2 Base model"""
    config = get_vmamba_base_config()
    config.input_channels = input_channels
    config.num_classes = num_classes
    config.deep_supervision = deep_supervision
    return VMUNetV2(config=config, scan_type=scan_type, **kwargs)


__all__ = [
    'VMUNetV2',
    'VMUNetV2Config',
    'vm_unet_v2_small',
    'vm_unet_v2_tiny',
    'vm_unet_v2_base',
    'get_vmamba_small_config',
    'get_vmamba_tiny_config',
    'get_vmamba_base_config',
]