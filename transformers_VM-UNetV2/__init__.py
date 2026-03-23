"""
Transformers VM-UNetV2
A PyTorch implementation of VM-UNetV2 using Hugging Face Mamba

Features:
- Complete 4-direction SS2D scanning
- VSSLayer_up and PatchExpand2D for decoder
- Integration with mamba_ssm library (if available)
- Pretrained weight loading functionality
"""

from .config import VMUNetV2Config, get_vmamba_small_config, get_vmamba_tiny_config, get_vmamba_base_config
from .model import VMUNetV2, vm_unet_v2_small, vm_unet_v2_tiny, vm_unet_v2_base
from .vmamba_local import (
    VSSLayer,
    VSSLayer_up,
    PatchExpand2D,
    PatchMerging2D,
    SS2D,
    SS2D_FourDirection,
    VSSBlock,
    MAMBA_SSM_AVAILABLE,
    SELECTIVE_SCAN_AVAILABLE,
)

__version__ = "1.1.0"

__all__ = [
    "VMUNetV2Config",
    "VMUNetV2",
    "vm_unet_v2_small",
    "vm_unet_v2_tiny", 
    "vm_unet_v2_base",
    "get_vmamba_small_config",
    "get_vmamba_tiny_config",
    "get_vmamba_base_config",
    "VSSLayer",
    "VSSLayer_up",
    "PatchExpand2D",
    "PatchMerging2D",
    "SS2D",
    "SS2D_FourDirection",
    "VSSBlock",
    "MAMBA_SSM_AVAILABLE",
    "SELECTIVE_SCAN_AVAILABLE",
]