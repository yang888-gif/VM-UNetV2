"""
VM-UNetV2 Model Configuration
Based on Hugging Face Mamba architecture
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class VMUNetV2Config:
    """Configuration for VM-UNetV2 model"""
    
    # Model architecture
    num_classes: int = 1
    input_channels: int = 3
    
    # Mamba backbone config
    hidden_size: int = 96  # Embedding dimension
    state_size: int = 16   # SSM state size
    num_hidden_layers: int = 4  # Number of stages
    expand: int = 2  # Expansion factor for inner dimension
    
    # Depth configuration (encoder)
    depths: list = None
    
    # Drop path rate for stochastic depth
    drop_path_rate: float = 0.2
    
    # Mid channel for decoder
    mid_channel: int = 48
    
    # Deep supervision
    deep_supervision: bool = True
    
    # Patch embedding
    patch_size: int = 4
    
    # Attention
    use_bias: bool = False
    
    def __post_init__(self):
        if self.depths is None:
            self.depths = [2, 2, 9, 2]


# Default configurations for different model sizes
def get_vmamba_small_config():
    """Small VM-UNetV2 configuration (matching original vmamba_small)"""
    return VMUNetV2Config(
        hidden_size=96,
        state_size=16,
        num_hidden_layers=4,
        depths=[2, 2, 9, 2],
        drop_path_rate=0.2,
        mid_channel=48,
    )


def get_vmamba_tiny_config():
    """Tiny VM-UNetV2 configuration"""
    return VMUNetV2Config(
        hidden_size=64,
        state_size=16,
        num_hidden_layers=4,
        depths=[2, 2, 2, 2],
        drop_path_rate=0.1,
        mid_channel=32,
    )


def get_vmamba_base_config():
    """Base VM-UNetV2 configuration"""
    return VMUNetV2Config(
        hidden_size=128,
        state_size=16,
        num_hidden_layers=4,
        depths=[2, 2, 9, 2],
        drop_path_rate=0.3,
        mid_channel=64,
    )
