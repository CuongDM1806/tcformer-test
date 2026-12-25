import time

import numpy as np
import torch


def latency_stats(model, input_shape, device="cuda:0", warmup=100, runs=500):
    """Single-sample forward-pass latency (ms): mean, median and 95th percentile.

    Every timed pass is measured on its own (synchronized on CUDA), so the
    spread is available as well as the mean.

    Parameters
    ----------
    model : torch.nn.Module  -  already on *any* device (will be moved inside)
    input_shape : tuple      -  e.g. (1, C, T)
    device : str             -  "cuda:0", "cpu", ...
    warmup : int             -  number of warm-up passes (not timed)
    runs : int               -  number of timed passes
    """
    dev = torch.device(device)
    model = model.to(dev).eval()
    dummy = torch.randn(*input_shape, device=dev)
    times = np.empty(runs)
    with torch.no_grad():
        for _ in range(warmup):      # fill kernels / autotuner caches
            model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        for k in range(runs):
            start = time.perf_counter()
            model(dummy)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            times[k] = time.perf_counter() - start
    times *= 1e3
    return {"mean": float(times.mean()), "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95))}


def measure_latency(model, input_shape, device="cuda:0", warmup=100, runs=500):
    """Mean single-sample forward-pass latency (ms)."""
    return latency_stats(model, input_shape, device, warmup, runs)["mean"]


def count_macs(model, input_shape):
    """Multiply-accumulates of one forward pass on one sample (CPU), or None.

    Counted with torch.utils.flop_counter (matmul, convolution and the other
    operators it knows; element-wise operations are not counted): MACs = FLOPs / 2.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    model = model.to("cpu").eval()
    counter = FlopCounterMode(display=False)
    try:
        with torch.no_grad(), counter:
            model(torch.randn(*input_shape))
    except Exception:            # an operator the counter cannot follow
        return None
    return counter.get_total_flops() / 2
