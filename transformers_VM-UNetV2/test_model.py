"""
Test script for transformers_VM-UNetV2
"""

import torch
import sys
import os
import importlib
from typing import Callable

sys.path.insert(0, '/Users/yangzy/PycharmProjects/VM-UNetV2')

# Import from the package using importlib due to hyphen in module name
transformers_vm_unetv2 = importlib.import_module('transformers_VM-UNetV2')
vm_unet_v2_small: Callable = transformers_vm_unetv2.vm_unet_v2_small
vm_unet_v2_tiny: Callable = transformers_vm_unetv2.vm_unet_v2_tiny
vm_unet_v2_base: Callable = transformers_vm_unetv2.vm_unet_v2_base


def test_model():
    print("Testing VM-UNetV2 models...")
    
    print("\n1. Testing Small model...")
    model = vm_unet_v2_small(input_channels=3, num_classes=1, deep_supervision=True)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Number of parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    print("\n2. Testing Tiny model...")
    model = vm_unet_v2_tiny(input_channels=3, num_classes=1, deep_supervision=True)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Number of parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    print("\n3. Testing Base model...")
    model = vm_unet_v2_base(input_channels=3, num_classes=1, deep_supervision=True)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Number of parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    print("\n4. Testing without deep supervision...")
    model = vm_unet_v2_small(input_channels=3, num_classes=1, deep_supervision=False)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    
    print("\n5. Testing with grayscale input...")
    model = vm_unet_v2_small(input_channels=1, num_classes=1, deep_supervision=True)
    x = torch.randn(2, 1, 256, 256)
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    
    print("\nAll tests passed!")


if __name__ == '__main__':
    test_model()
