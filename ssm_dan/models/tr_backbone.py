"""Transformer-swap control backbone (E1 "TR" lines).

``TRBackbone`` is ``SSMBackbone`` with its selective-SSM blocks replaced by the
transformer encoder of TCFormer (pre-LayerNorm grouped-query attention with
rotary position embedding and a GELU MLP, quadratic drop-path schedule). The
convolutional stem, the token mixer, the reduction, the grouped TCN head, the
temporal pooling 0.5 * (last step + whole-trial mean) and the learned group
weights of the classifier are SSMBackbone's own, so a TR run and the matching
SSM run differ only in the sequence block. The upstream TCFormer baseline
differs from it in two more places (last-step pooling, plain group mean).
"""
from typing import Sequence

import torch
from torch import nn
from einops.layers.torch import Rearrange

from .backbone import MultiKernelConvBlock, SSMBackbone, TCNHead
from .baselines.tcformer import _TransformerBlock, _build_rotary_cache
from .lightning import ClassificationModule


class TRBackbone(SSMBackbone):
    """Convolutional stem -> transformer encoder (TCFormer) -> grouped TCN head."""

    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        F1: int = 32,
        temp_kernel_lengths: Sequence[int] = (20, 32, 64),
        pool_length_1: int = 8,
        pool_length_2: int = 7,
        D: int = 2,
        dropout_conv: float = 0.4,
        d_group: int = 16,
        tcn_depth: int = 2,
        kernel_length_tcn: int = 4,
        dropout_tcn: float = 0.3,
        use_group_attn: bool = True,
        q_heads: int = 4,
        kv_heads: int = 2,
        trans_depth: int = 5,
        trans_dropout: float = 0.4,
        drop_path_max: float = 0.25,
    ):
        nn.Module.__init__(self)          # SSMBackbone's modules except the sequence block, same order
        if trans_depth < 1:
            raise ValueError("trans_depth must be positive.")
        self.n_classes = n_classes
        self.n_groups = len(temp_kernel_lengths)
        self.d_model = d_group * self.n_groups
        self.feature_dim = d_group * (self.n_groups + 1)

        self.rearrange = Rearrange("b c seq -> b seq c")
        self.conv_block = MultiKernelConvBlock(n_channels, temp_kernel_lengths, F1, D, pool_length_1,
                                               pool_length_2, dropout_conv, d_group, use_group_attn)
        self.mix = nn.Sequential(
            nn.Conv1d(self.d_model, self.d_model, kernel_size=1, groups=1, bias=False),
            nn.BatchNorm1d(self.d_model),
            nn.SiLU(),
        )
        # Drop-path rate grows quadratically from 0 to drop_path_max with depth (as for the SSM blocks).
        drop_rates = torch.linspace(0, 1, trans_depth) ** 2 * drop_path_max
        self.register_buffer("_cos", None, persistent=False)
        self.register_buffer("_sin", None, persistent=False)
        self.transformer_blocks = nn.ModuleList(
            _TransformerBlock(self.d_model, q_heads, kv_heads, dropout=trans_dropout,
                              drop_path_rate=drop_rates[i].item())
            for i in range(trans_depth)
        )
        self.reduce = nn.Sequential(
            Rearrange("b t c -> b c t"),
            nn.Conv1d(self.d_model, d_group, kernel_size=1, groups=1, bias=False),
            nn.BatchNorm1d(d_group),
            nn.SiLU(),
        )
        self.tcn_head = TCNHead(self.feature_dim, self.n_groups + 1, tcn_depth,
                                kernel_length_tcn, dropout_tcn, n_classes)

    def _rotary_cache(self, seq_len: int, device: torch.device):
        """RoPE tables (built once, extended when a longer sequence arrives), as in TCFormer."""
        if self._cos is None or self._cos.shape[0] < seq_len:
            cos, sin = _build_rotary_cache(self.transformer_blocks[0].attn.head_dim, seq_len, device)
            self._cos, self._sin = cos.to(device), sin.to(device)
        return self._cos, self._sin

    def extract_temporal_features(self, x):                     # x: [B, C, T]
        conv_features = self.conv_block(x)
        tokens = self.rearrange(self.mix(conv_features))
        cos, sin = self._rotary_cache(tokens.size(1), tokens.device)
        for block in self.transformer_blocks:
            tokens = block(tokens, cos, sin)
        features = torch.cat((conv_features, self.reduce(tokens)), dim=1)
        return self.tcn_head.extract_temporal_features(features)


TR_BACKBONE_KWARGS = (
    "F1", "temp_kernel_lengths", "pool_length_1", "pool_length_2", "D", "dropout_conv", "d_group",
    "tcn_depth", "kernel_length_tcn", "dropout_tcn", "use_group_attn", "q_heads", "kv_heads",
    "trans_depth", "trans_dropout", "drop_path_max",
)
SSM_ONLY_KWARGS = ("ssm_directions", "ssm_dropout", "ssm_d_state", "ssm_d_conv", "ssm_scan")


class TRSourceOnly(ClassificationModule):
    """The transformer-swap backbone trained on labeled source data only (E1 TR-SO)."""

    def __init__(self, n_channels: int, n_classes: int, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k not in SSM_ONLY_KWARGS}   # shared ssm_dan model_kwargs
        backbone = {k: kwargs.pop(k) for k in TR_BACKBONE_KWARGS if k in kwargs}
        super().__init__(TRBackbone(n_channels=n_channels, n_classes=n_classes, **backbone),
                         n_classes, **backbone, **kwargs)
