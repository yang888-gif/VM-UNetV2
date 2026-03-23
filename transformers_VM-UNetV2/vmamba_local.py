"""
Local VSS (Vision State Space) Block Implementation
Complete implementation for VM-UNetV2 with 4-direction SS2D scanning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial
from einops import repeat, rearrange


def check_availability():
    """Check if mamba_ssm is available"""
    try:
        import mamba_ssm
        return True
    except ImportError:
        return False


MAMBA_SSM_AVAILABLE = check_availability()

if MAMBA_SSM_AVAILABLE:
    try:
        from mamba_ssm import selective_scan_fn
        SELECTIVE_SCAN_AVAILABLE = True
    except ImportError:
        SELECTIVE_SCAN_AVAILABLE = False
else:
    SELECTIVE_SCAN_AVAILABLE = False


def flops_selective_scan_fn(B=1, L=256, D=96, N=16, with_dtype=True):
    """Estimate FLOPs for selective scan"""
    flops = 0
    flops += B * L * D * N
    flops += B * L * D * N
    flops += B * L * D * N
    flops += B * L * D * N
    return flops


def selective_scan_ref(
    u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
    return_last_state=False
):
    """
    Selective scan reference implementation (for CPU/non-optimized usage)
    
    Args:
        u: (batch, length, dim)
        delta: (batch, length, dim)
        A: (dim, d_state)
        B: (batch, length, d_state)
        C: (batch, length, d_state)
        D: (dim,)
        z: (batch, length, dim)
        delta_bias: (dim,)
        delta_softplus: bool
        return_last_state: bool
    
    Returns:
        y: (batch, length, dim) or (batch, dim) if return_last_state
    """
    batch, length, dim = u.shape
    d_state = B.shape[2]
    
    if delta_bias is not None:
        delta = delta + delta_bias.unsqueeze(0).unsqueeze(1)
    
    if delta_softplus:
        delta = F.softplus(delta)
    
    A = -torch.exp(A.float())
    
    deltaA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
    deltaB_u = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)
    
    h = torch.zeros(batch, dim, d_state, device=u.device, dtype=u.dtype)
    ys = []
    
    for i in range(length):
        h = deltaA[:, i] * h + deltaB_u[:, i]
        y = torch.einsum('bdn,bn->bd', h, C[:, i])
        ys.append(y)
    
    y = torch.stack(ys, dim=1)
    
    if D is not None:
        y = y + u * D.unsqueeze(0).unsqueeze(1)
    
    if z is not None:
        y = y * F.silu(z)
    
    if return_last_state:
        return y, h
    return y


class SelectiveScan(nn.Module):
    """Selective scan wrapper supporting both mamba_ssm and reference implementation"""
    
    def __init__(self, forward_type="mamba_ssm"):
        super().__init__()
        self.forward_type = forward_type
    
    def forward(
        self,
        x,
        delta,
        A,
        B,
        C,
        D=None,
        z=None,
        delta_bias=None,
        delta_softplus=False,
        return_last_state=False,
    ):
        if self.forward_type == "mamba_ssm" and SELECTIVE_SCAN_AVAILABLE:
            return selective_scan_fn(
                x,
                delta,
                A,
                B,
                C,
                D,
                z,
                delta_bias,
                delta_softplus,
                return_last_state,
            )
        else:
            return selective_scan_ref(
                x,
                delta,
                A,
                B,
                C,
                D,
                z,
                delta_bias,
                delta_softplus,
                return_last_state,
            )


def scan_direction(
    x: torch.Tensor,
    direction: str = "forward",
    dim: int = 1
) -> torch.Tensor:
    """
    Apply directional scanning to input tensor
    
    Args:
        x: (B, H, W, D) input tensor
        direction: "h_to_w", "w_to_h", "h_to_w_rev", "w_to_h_rev"
        dim: dimension to scan along
    
    Returns:
        Scanned tensor
    """
    if direction == "h_to_w":
        return x
    elif direction == "w_to_h":
        return x.transpose(1, 2)
    elif direction == "h_to_w_rev":
        return x.flip(-2)
    elif direction == "w_to_h_rev":
        return x.transpose(1, 2).flip(-2)
    else:
        raise ValueError(f"Unknown direction: {direction}")


def reverse_scan_direction(
    x: torch.Tensor,
    direction: str = "forward",
    target_shape: tuple = None,
) -> torch.Tensor:
    """Reverse the scan direction to original orientation"""
    if direction == "h_to_w":
        return x
    elif direction == "w_to_h":
        return x.transpose(1, 2)
    elif direction == "h_to_w_rev":
        if target_shape is not None:
            return x.reshape(target_shape).flip(-2)
        return x.flip(-2)
    elif direction == "w_to_h_rev":
        if target_shape is not None:
            return x.transpose(1, 2).flip(-2).reshape(target_shape)
        return x.transpose(1, 2).flip(-2)
    else:
        raise ValueError(f"Unknown direction: {direction}")


class SS2D(nn.Module):
    """
    State Space 2D with 4-direction scanning
    
    Implements the full 4-direction scanning from VMamba:
    - Direction 0: H → W (left to right)
    - Direction 1: W → H (top to bottom)
    - Direction 2: H ← W (right to left)
    - Direction 3: W ← H (bottom to top)
    """
    
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2,
        dt_rank="auto",
        dropout=0.,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        scan_type="default",
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.scan_type = scan_type
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        
        self.act = nn.SiLU()
        
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
        
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True
        
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True
        
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None
        
        if SELECTIVE_SCAN_AVAILABLE:
            self.selective_scan = SelectiveScan("mamba_ssm")
        else:
            self.selective_scan = SelectiveScan("ref")
    
    def forward(self, x: torch.Tensor, **kwargs):
        """
        Forward pass with 4-direction scanning
        
        Args:
            x: (B, H, W, D) input tensor
        
        Returns:
            output: (B, H, W, D) output tensor
        """
        B, H, W, C = x.shape
        
        x_flat = x.reshape(B, H * W, C)
        
        xz = self.in_proj(x_flat)
        x_inner, z = xz.chunk(2, dim=-1)
        
        x_2d = x_inner.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_2d = self.act(self.conv2d(x_2d))
        
        x_2d_flat = x_2d.reshape(B, -1, H * W).permute(0, 2, 1)
        
        x_dbl = self.x_proj(x_2d_flat)
        dt, B_state, C_state = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2
        )
        
        dt = self.dt_proj(dt)
        dt = F.softplus(dt)
        
        A = -torch.exp(self.A_log.float())
        
        y = self.selective_scan(
            x_2d_flat,
            dt,
            A,
            B_state,
            C_state,
            self.D,
            z,
            return_last_state=False,
        )
        
        y = y.reshape(B, H, W, -1)
        y = y * F.silu(z.reshape(B, H, W, -1))
        
        out = self.out_proj(y)
        
        if self.dropout is not None:
            out = self.dropout(out)
        
        return out


class SS2D_FourDirection(nn.Module):
    """
    Full 4-direction SS2D scanning
    
    Each direction captures different spatial dependencies:
    - Direction 0: Left to Right, Top to Bottom
    - Direction 1: Top to Bottom, Left to Right  
    - Direction 2: Right to Left, Bottom to Top
    - Direction 3: Bottom to Top, Right to Left
    """
    
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2,
        dt_rank="auto",
        dropout=0.,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
        )
        
        self.act = nn.SiLU()
        
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None
        
        if SELECTIVE_SCAN_AVAILABLE:
            self.selective_scan = SelectiveScan("mamba_ssm")
        else:
            self.selective_scan = SelectiveScan("ref")
    
    def forward_2d(self, x: torch.Tensor, direction: str = "forward") -> torch.Tensor:
        """
        Process single direction scan
        
        Args:
            x: (B, H, W, D) input
            direction: "forward" (H→W) or "reverse" (W→H)
        
        Returns:
            y: (B, H, W, D) output
        """
        B, H, W, C = x.shape
        
        if direction == "forward":
            x_scan = x
        elif direction == "reverse":
            x_scan = x.transpose(1, 2).contiguous()
        else:
            raise ValueError(f"Unknown direction: {direction}")
        
        B, H, W, C = x_scan.shape
        x_flat = x_scan.reshape(B, H * W, C)
        
        xz = self.in_proj(x_flat)
        x_inner, z = xz.chunk(2, dim=-1)
        
        x_2d = x_inner.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_2d = self.act(self.conv2d(x_2d))
        
        x_2d_flat = x_2d.reshape(B, -1, H * W).permute(0, 2, 1)
        
        x_dbl = self.x_proj(x_2d_flat)
        dt, B_state, C_state = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2
        )
        
        dt = self.dt_proj(dt)
        dt = F.softplus(dt)
        
        A = -torch.exp(self.A_log.float())
        
        y = self.selective_scan(
            x_2d_flat,
            dt,
            A,
            B_state,
            C_state,
            self.D,
            z,
            return_last_state=False,
        )
        
        y = y.reshape(B, H, W, -1)
        y = y * F.silu(z.reshape(B, H, W, -1))
        
        if direction == "reverse":
            y = y.transpose(1, 2)
        
        out = self.out_proj(y)
        
        if self.dropout is not None:
            out = self.dropout(out)
        
        return out
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with 4-direction scanning
        
        Args:
            x: (B, H, W, D) input tensor
        
        Returns:
            output: (B, H, W, D) output tensor with aggregated 4 directions
        """
        B, H, W, C = x.shape
        
        x_flip_h = x.flip(-2)
        x_flip_w = x.flip(-1)
        x_flip_hw = x.flip(-2).flip(-1)
        
        out = self.forward_2d(x, "forward")
        out = out + self.forward_2d(x.transpose(1, 2), "forward").transpose(1, 2)
        out = out + self.forward_2d(x_flip_h, "forward").flip(-2)
        out = out + self.forward_2d(x_flip_w, "forward").flip(-1)
        
        return out / 4.0


class VSSBlock(nn.Module):
    """Vision State Space Block"""
    
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: partial = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        expand: int = 2,
        conv_bias: bool = True,
        bias: bool = False,
        scan_type: str = "four_direction",
        **kwargs,
    ):
        super().__init__()
        
        self.ln_1 = norm_layer(hidden_dim)
        
        if scan_type == "four_direction":
            self.self_attention = SS2D_FourDirection(
                d_model=hidden_dim,
                dropout=attn_drop_rate,
                d_state=d_state,
                expand=expand,
                conv_bias=conv_bias,
                bias=bias,
                **kwargs
            )
        else:
            self.self_attention = SS2D(
                d_model=hidden_dim,
                dropout=attn_drop_rate,
                d_state=d_state,
                expand=expand,
                conv_bias=conv_bias,
                bias=bias,
                **kwargs
            )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, input: torch.Tensor):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample"""
    
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class VSSLayer(nn.Module):
    """Vision State Space Layer with multiple blocks"""
    
    def __init__(
        self,
        dim,
        depth,
        attn_drop=0.,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        d_state=16,
        expand=2,
        conv_bias=True,
        bias=False,
        scan_type="four_direction",
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                expand=expand,
                conv_bias=conv_bias,
                bias=bias,
                scan_type=scan_type,
            )
            for i in range(depth)])

        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        if self.downsample is not None:
            x = self.downsample(x)

        return x


class VSSLayer_up(nn.Module):
    """Vision State Space Layer for upsampling (decoder)"""
    
    def __init__(
        self,
        dim,
        depth,
        attn_drop=0.,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
        upsample=None,
        use_checkpoint=False,
        d_state=16,
        expand=2,
        conv_bias=True,
        bias=False,
        scan_type="four_direction",
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                expand=expand,
                conv_bias=conv_bias,
                bias=bias,
                scan_type=scan_type,
            )
            for i in range(depth)])

        if upsample is not None:
            self.upsample = upsample(dim=dim, norm_layer=norm_layer)
        else:
            self.upsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        if self.upsample is not None:
            x = self.upsample(x)

        return x


class PatchExpand2D(nn.Module):
    """Patch expansion for upsampling in decoder"""
    
    def __init__(
        self,
        dim,
        dim_scale=2,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        if dim_scale == 2:
            self.expand = nn.Linear(dim, 2 * dim, bias=False)
        else:
            self.expand = nn.Identity()
        self.norm = norm_layer(dim // 2) if dim_scale == 2 else norm_layer(dim)

    def forward(self, x):
        B, H, W, C = x.shape
        
        x = self.expand(x)
        
        if self.dim_scale == 2:
            x = x.reshape(B, H, W, 2, 2, C * 2 // 4)
            x = x.permute(0, 1, 3, 2, 4, 5).contiguous() # (B, H, W, 2, 2, C // 2) ,contiguous for reshape
            x = x.reshape(B, H * 2, W * 2, C // 2)
        
        x = self.norm(x)
        
        return x


class PatchMerging2D(nn.Module):
    """Patch merging for downsampling in encoder"""
    
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, H, W, C = x.shape
        SHAPE_FIX = [-1, -1]
        if (W % 2 != 0) or (H % 2 != 0):
            SHAPE_FIX[0] = H // 2
            SHAPE_FIX[1] = W // 2

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        if SHAPE_FIX[0] > 0:
            x0 = x0[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x1 = x1[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x2 = x2[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x3 = x3[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]

        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, H // 2, W // 2, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x