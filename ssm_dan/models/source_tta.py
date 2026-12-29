"""The source-only backbone with IM-TTA at test time.

``SSMSourceOnlyTTA`` is ``SSMSourceOnly`` (backbone + classifier, trained on labeled source
data only; no RA, AutoDIAL, aligner or domain head) with SSM-DAN's Stage 2 added. Training,
network and checkpoint are those of ``SSMSourceOnly``; at test time IM-TTA updates only the
affine parameters (gamma, beta) of the backbone BatchNorm layers:

* offline (``tta_mode="batch"``): InfoMax over the whole evaluation session, as SSM-DAN;
* online (``tta_mode="online"``): trials one at a time in recording order, each predicted
  before the update, as SSM-DAN's online mode, T-TIME and BFT.

Both are SSM-DAN's own functions (``SSMDAN._run_im_tta`` and ``SSMDAN.predict_online``), so the
adaptation rule, optimizer and settings are the same; without AutoDIAL and aligner they act on
the backbone alone.

``TRSourceOnlyTTA`` is the same for ``TRSourceOnly`` (E1 TR-SO / TR-ZON): the transformer-swap
backbone, its checkpoint that of ``TRSourceOnly``.
"""
from torch import nn

from .backbone import SSMSourceOnly
from .ssm_dan import SSMDAN
from .tr_backbone import TRSourceOnly

TTA_KEYS = ("im_tta_steps", "im_tta_lr", "im_tta_diversity_weight", "tta_mode", "online_window",
            "online_steps")


class SSMSourceOnlyTTA(SSMSourceOnly):
    def __init__(self, n_channels: int, n_classes: int, im_tta_steps: int = 5, im_tta_lr: float = 1e-4,
                 im_tta_diversity_weight: float = 1.0, tta_mode: str = "batch", online_window: int = 8,
                 online_steps: int = 1, **kwargs):
        super().__init__(n_channels, n_classes, **kwargs)
        self._init_tta(im_tta_steps, im_tta_lr, im_tta_diversity_weight, tta_mode, online_window, online_steps)

    def _init_tta(self, im_tta_steps, im_tta_lr, im_tta_diversity_weight, tta_mode, online_window,
                  online_steps):
        if im_tta_steps < 0 or im_tta_diversity_weight < 0 or im_tta_lr <= 0:
            raise ValueError("IM-TTA steps and weights must be non-negative, the learning rate positive.")
        if tta_mode not in ("batch", "online"):
            raise ValueError("tta_mode must be 'batch' or 'online'.")
        if online_window < 2 or online_steps < 0:
            raise ValueError("online_window must be >= 2 and online_steps >= 0.")
        self.im_tta_steps = int(im_tta_steps)
        self.im_tta_lr = float(im_tta_lr)
        self.im_tta_diversity_weight = float(im_tta_diversity_weight)
        self.tta_mode = tta_mode
        self.online_window = int(online_window)
        self.online_steps = int(online_steps)
        # What SSM-DAN's Stage-2 functions expect, empty here: no AutoDIAL, an identity in
        # place of the aligner (no parameters: the checkpoint is that of SSMSourceOnly).
        self.domain_norm = None
        self.recalibrate_target_statistics = False
        self.aligner = nn.Identity()
        self._inference_domain = "target"

    def adapt_to_target(self, target_loader):
        """Offline IM-TTA on the evaluation trials (labels in the loader are never read)."""
        stats = self._run_im_tta(target_loader) if self.im_tta_steps > 0 else None
        self.eval()
        return stats

    _run_im_tta = SSMDAN._run_im_tta
    predict_online = SSMDAN.predict_online


class TRSourceOnlyTTA(TRSourceOnly):
    """``TRSourceOnly`` with SSM-DAN's IM-TTA at test time (see the module docstring)."""

    def __init__(self, n_channels: int, n_classes: int, im_tta_steps: int = 5, im_tta_lr: float = 1e-4,
                 im_tta_diversity_weight: float = 1.0, tta_mode: str = "batch", online_window: int = 8,
                 online_steps: int = 1, **kwargs):
        super().__init__(n_channels, n_classes, **kwargs)
        self._init_tta(im_tta_steps, im_tta_lr, im_tta_diversity_weight, tta_mode, online_window, online_steps)

    _init_tta = SSMSourceOnlyTTA._init_tta
    adapt_to_target = SSMSourceOnlyTTA.adapt_to_target
    _run_im_tta = SSMDAN._run_im_tta
    predict_online = SSMDAN.predict_online
