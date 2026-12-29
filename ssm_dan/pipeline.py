"""Train and evaluate one LOSO fold (one target subject).

Lightning methods (SSM-DAN, its variants and the end-to-end baselines):

1. Stage 1: train on the sources (and, with domain adaptation, the unlabeled
   earlier target sessions); keep the checkpoint with the best accuracy on the
   labeled source validation sessions. Target labels are never read.
2. Optionally score the same weights without IM-TTA (``no_tta_*``).
3. Stage 2 (SSM-DAN): label-free adaptation on the evaluation trials.
4. Score the evaluation session(s) (``test_*``, with macro-F1) and the auxiliary
   all-session view (``all_sessions_*``); measure single-trial latency (CPU, and
   GPU if present: mean, median, 95th percentile), MACs, the time of Stage 2
   (offline: the whole adaptation; online: every prediction and every update),
   peak memory, and record the code commit. The logits of every evaluation
   trial, in recording order, go to ``predictions/S<id>.npz``.

``stage1_checkpoints=DIR`` skips step 1 and loads ``DIR/S<id>.ckpt`` from an
earlier run of the same configuration (for example to rerun Stage 2 only).
With ``adaptation_kwargs.tta_mode: online`` steps 2-4 run causally, one trial
at a time (``SSMDAN.predict_online``); the all-session view is then skipped.
With ``online_eval: true`` (variant ``offline_online``) one Stage-1 training is
scored both ways: offline as above, then, from the same Stage-1 weights, online
(``online_test_*``, ``online_no_tta_*``) and without IM-TTA on the online trials
(``causal_no_tta_*``). Online scoring reads the evaluation session preprocessed
causally when ``preprocessing.causal_online_test`` is set and the dataset filters
or resamples (Zhou2016, OpenBMI; see ssm_dan.data.causal); training and offline
scoring keep the offline preprocessing.
"""
import copy
import gc
import os
import resource
import subprocess
import time
from pathlib import Path

if os.environ.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
    os.environ["MPLBACKEND"] = "Agg"   # notebook backends are absent in subprocesses

import numpy as np
import torch
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from . import config as cfg
from .data import get_datamodule_cls
from .models import get_model_cls
from .models.backbone import rename_legacy_keys
from .utils.latency import count_macs, latency_stats
from .utils.plotting import plot_confusion_matrix, plot_curve
from .utils.seed import seed_everything


class MetricsCallback(Callback):
    """Collect per-epoch train/validation metrics and print them every n epochs."""

    def __init__(self, log_every_n_epochs=0):
        super().__init__()
        self.log_every_n_epochs = max(0, int(log_every_n_epochs))
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    def _collect(self, trainer, names):
        for name in names:
            if name in trainer.callback_metrics:
                self.history[name].append(trainer.callback_metrics[name].cpu().item())

    def on_train_epoch_end(self, trainer, pl_module):
        self._collect(trainer, ("train_loss", "train_acc"))

    def on_validation_epoch_end(self, trainer, pl_module):
        self._collect(trainer, ("val_loss", "val_acc"))
        epoch = trainer.current_epoch + 1
        if self.log_every_n_epochs and (epoch % self.log_every_n_epochs == 0 or epoch == trainer.max_epochs):
            values = []
            for name in ("train_loss", "train_acc", "val_loss", "val_acc"):
                if name in trainer.callback_metrics:
                    value = trainer.callback_metrics[name].detach().cpu().item()
                    values.append(f"{name}={value * 100:.2f}%" if name.endswith("acc") else f"{name}={value:.4f}")
            pl_module.print(f"Epoch {epoch}/{trainer.max_epochs} | " + " | ".join(values))


def _trainer(config, gpu, callbacks):
    if torch.cuda.is_available():
        accelerator, devices = "auto", [gpu]
    else:
        accelerator, devices = "cpu", 1
    return Trainer(
        max_epochs=config["max_epochs"],
        accumulate_grad_batches=config["preprocessing"].get("accumulate_grad_batches", 1),
        devices=devices,
        accelerator=accelerator,
        strategy="auto",
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=config.get("enable_progress_bar", False),
        enable_checkpointing=True,
        callbacks=callbacks,
    )


def _scores(result):
    return {"acc": float(result["test_acc"]), "loss": float(result["test_loss"]),
            "kappa": float(result["test_kappa"])}


def macro_f1(counts):
    """Unweighted mean over classes of F1, from a confusion matrix (rows: true, columns: predicted)."""
    counts = np.asarray(counts, dtype=float)
    true_positive = np.diagonal(counts)
    precision = true_positive / np.clip(counts.sum(axis=0), 1, None)
    recall = true_positive / np.clip(counts.sum(axis=1), 1, None)
    return float(np.mean(2 * precision * recall / np.clip(precision + recall, 1e-12, None)))


_COMMIT = None


def code_commit():
    """Commit of the code that runs (git HEAD of the repository; SSM_DAN_COMMIT if there is no git)."""
    global _COMMIT
    if _COMMIT is None:
        try:
            _COMMIT = subprocess.run(["git", "-C", str(cfg.ROOT), "rev-parse", "HEAD"], capture_output=True,
                                     text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            _COMMIT = os.environ.get("SSM_DAN_COMMIT", "unknown")
    return _COMMIT


def _gpu_peak_mb(gpu):
    """Peak memory allocated by tensors on this GPU since the last reset (MB), or None."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return None
    try:
        return torch.cuda.max_memory_allocated(gpu) / 2 ** 20
    except RuntimeError:
        return None


def _reset_gpu_peak(gpu):
    # Before the first CUDA allocation of the process there is nothing to reset (and
    # reset_peak_memory_stats raises "Invalid device argument").
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            torch.cuda.reset_peak_memory_stats(gpu)
        except RuntimeError:
            pass


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine()


def _save_predictions(out_dir, subject_id, labels, **logits):
    """Logits of every evaluation trial in recording order (trial_index 0..n-1 of the evaluation loader)."""
    folder = Path(out_dir) / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"trial_index": np.arange(len(labels)), "labels": np.asarray(labels, dtype=np.int64)}
    for name, value in logits.items():
        if value is not None:
            value = np.asarray(value, dtype=np.float32)
            arrays[f"{name}_logits"] = value
            arrays[f"{name}_predictions"] = value.argmax(axis=1)
    np.savez_compressed(folder / f"S{subject_id:02d}.npz", **arrays)


def run_lightning_fold(config, subject_id, out_dir: Path, gpu=0):
    datamodule_cls = get_datamodule_cls(config["dataset"])
    model_cls = get_model_cls(config["model"])
    kwargs = cfg.model_kwargs(config)
    kwargs.update(n_channels=datamodule_cls.channels, n_classes=datamodule_cls.classes)

    seed_everything(config["seed"])
    _reset_gpu_peak(gpu)
    metrics = MetricsCallback(config.get("log_every_n_epochs", 10))
    checkpoint_name = f"S{subject_id:02d}"
    reuse_dir = config.get("stage1_checkpoints")
    for stale in ([] if reuse_dir else (out_dir / "checkpoints").glob(f"{checkpoint_name}*.ckpt")):
        stale.unlink()   # a rerun must not pick up an older checkpoint
    best = ModelCheckpoint(dirpath=out_dir / "checkpoints", filename=checkpoint_name, monitor="val_acc",
                           mode="max", save_top_k=1, save_last=False, auto_insert_metric_name=False)
    trainer = _trainer(config, gpu, [metrics, best])
    datamodule = datamodule_cls(config["preprocessing"], subject_id=subject_id)
    model = model_cls(**kwargs)
    param_count = sum(p.numel() for p in model.parameters())

    online = getattr(model, "tta_mode", "batch") == "online"
    joint = bool(config.get("online_eval")) and not online     # offline, then online from Stage 1
    if joint and not hasattr(model, "predict_online"):
        raise ValueError(f"online_eval needs a model with predict_online; {config['model']} has none.")
    if (online or joint) and config["preprocessing"].get("ra_reference") == "per_session":
        raise ValueError("Online Stage 2 needs a causal RA reference; per_session uses the whole evaluation session.")
    datamodule.online_test_wanted = online or joint

    # ---------------- Stage 1 ----------------
    if reuse_dir:
        path = Path(reuse_dir) / f"{checkpoint_name}.ckpt"
        if not path.exists():   # checkpoints of the development code: subject_<id>_best-<epoch>-<val>.ckpt
            legacy = sorted(Path(reuse_dir).glob(f"subject_{subject_id}_best-*.ckpt"))
            path = legacy[0] if len(legacy) == 1 else path
        if not path.exists():
            raise FileNotFoundError(f"Stage-1 checkpoint not found: {path}")
        datamodule.prepare_data()
        datamodule.setup("fit")
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(rename_legacy_keys(state["state_dict"]))
        model.trainer = trainer      # self.print goes through the trainer
        scores = [v.get("best_model_score") for k, v in state.get("callbacks", {}).items()
                  if "ModelCheckpoint" in str(k) and isinstance(v, dict)]
        best_val_acc = float(scores[0]) if scores and scores[0] is not None else float("nan")
        train_minutes = None
        print(f"Stage 1 reused from {path} | subject {subject_id} | val_acc={best_val_acc * 100:.2f}%", flush=True)
    else:
        started = time.time()
        trainer.fit(model, datamodule=datamodule)
        train_minutes = (time.time() - started) / 60
        if not best.best_model_path:
            raise RuntimeError(f"No source-validation checkpoint was saved for subject {subject_id}.")
        model.load_state_dict(torch.load(best.best_model_path, map_location="cpu", weights_only=False)["state_dict"])
        best_val_acc = float(best.best_model_score)
        print(f"Best source-validation checkpoint | subject {subject_id} | val_acc={best_val_acc * 100:.2f}%",
              flush=True)

    # Reuse the prepared loaders (trainer.test(datamodule=...) would reload every subject).
    test_loader = datamodule.test_dataloader()
    online_loader = datamodule.online_test_dataloader() if (online or joint) else None
    online_preprocessing = "causal" if datamodule.online_test_dataset is not None else "as_training"
    stage1_state = copy.deepcopy(model.state_dict()) if joint else None
    all_loader = datamodule.all_target_dataloader() if datamodule.all_target_dataset is not None else None
    datamodule.dataset = datamodule.train_dataset = datamodule.val_dataset = None
    datamodule.target_dataset = datamodule.all_target_dataset = None
    gc.collect()

    record = {"subject_id": subject_id, "best_val_acc": best_val_acc, "param_count": int(param_count),
              "commit": code_commit()}
    if train_minutes is not None:
        record["train_time_min"] = train_minutes
        record["stage1_peak_gpu_mb"] = _gpu_peak_mb(gpu)
    else:
        record["stage1_checkpoint"] = str(path)
    labels = torch.cat([batch[1] for batch in test_loader]).numpy()
    if online or joint:
        record["online_test_preprocessing"] = online_preprocessing
        online_labels = torch.cat([batch[1] for batch in online_loader]).numpy()
        if not np.array_equal(online_labels, labels):
            raise RuntimeError("The online evaluation trials differ from the offline ones.")
    if online:
        online_record, logits, counts = _run_online(model, model_cls, kwargs, trainer, online_loader, config,
                                                    subject_id, datamodule_cls, gpu, causal=online_preprocessing)
        record.update(online_record)
        if hasattr(model, "autodial_alpha") and model.autodial_alpha() is not None:
            record["autodial_alpha"] = model.autodial_alpha()
        _save_predictions(out_dir, subject_id, labels, **logits)
        return _finish_record(record, model, datamodule, datamodule_cls, _percent(counts), metrics, out_dir,
                              subject_id, gpu)

    # ---------------- same weights without IM-TTA ----------------
    no_tta_logits = None
    if (config.get("evaluate_without_im_tta") and hasattr(model, "adapt_to_target")
            and getattr(model, "im_tta_steps", 0) > 0):
        reference = model_cls(**kwargs)
        reference.load_state_dict(model.state_dict())
        reference.to(next(model.parameters()).device)
        reference.trainer = trainer          # adapt_to_target prints through the trainer
        # Stage 1 as trained (access group G1): no IM-TTA, and the AutoDIAL target statistics stay
        # the running moments of the earlier target sessions stored in the checkpoint; nothing is
        # estimated on the evaluation session before predicting.
        reference._inference_domain = "target"
        reference.eval()
        no_tta = _scores(trainer.test(reference, dataloaders=test_loader, verbose=False)[0])
        no_tta["macro_f1"] = macro_f1(reference.test_counts.numpy())
        no_tta_logits = reference.test_logits.numpy()
        record.update({f"no_tta_{k}": v for k, v in no_tta.items()})
        record["no_tta_confusion_counts"] = reference.test_counts.numpy().astype(int).tolist()
        print(f"TARGET SUBJECT {subject_id} WITHOUT IM-TTA (Stage 1, earlier-session statistics) | "
              f"acc={no_tta['acc'] * 100:.2f}% | kappa={no_tta['kappa']:.4f}", flush=True)
        del reference
        gc.collect()

    # ---------------- Stage 2 and evaluation ----------------
    _reset_gpu_peak(gpu)
    if hasattr(model, "adapt_to_target"):
        device = next(model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        model.adapt_to_target(test_loader)    # labels in the loader are never read
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record["adapt_time_s"] = time.perf_counter() - started
        record["adapt_steps"] = int(getattr(model, "im_tta_steps", 0))
    if hasattr(model, "autodial_alpha") and model.autodial_alpha() is not None:
        record["autodial_alpha"] = model.autodial_alpha()
    started = time.time()
    test = _scores(trainer.test(model, dataloaders=test_loader, verbose=False)[0])
    record["test_time_s"] = time.time() - started
    record["stage2_peak_gpu_mb"] = _gpu_peak_mb(gpu)
    test["macro_f1"] = macro_f1(model.test_counts.numpy())
    record.update({f"test_{k}": v for k, v in test.items()})
    record["confusion_counts"] = model.test_counts.numpy().astype(int).tolist()
    confusion_pct = model.test_confmat.numpy().copy()
    if not joint:      # with online_eval, saved below together with the online logits
        _save_predictions(out_dir, subject_id, labels, test=model.test_logits.numpy(), no_tta=no_tta_logits)
    print(f"TARGET SUBJECT {subject_id} {datamodule_cls.primary_test_label} | acc={test['acc'] * 100:.2f}% | "
          f"kappa={test['kappa']:.4f} | loss={test['loss']:.4f}", flush=True)

    if all_loader is not None:
        aux = _scores(trainer.test(model, dataloaders=all_loader, verbose=False)[0])
        record.update({f"all_sessions_{k}": v for k, v in aux.items()})
        print(f"TARGET SUBJECT {subject_id} {datamodule_cls.auxiliary_test_label} (auxiliary) | "
              f"acc={aux['acc'] * 100:.2f}%", flush=True)

    if joint:
        extra_logits = _run_joint_online(stage1_state, model_cls, kwargs, trainer, online_loader, config,
                                         subject_id, datamodule_cls, gpu, online_preprocessing, record)
        _save_predictions(out_dir, subject_id, labels, test=model.test_logits.numpy(), no_tta=no_tta_logits,
                          **extra_logits)

    return _finish_record(record, model, datamodule, datamodule_cls, confusion_pct, metrics, out_dir, subject_id,
                          gpu)


def _online_scores(logits, labels, n_classes):
    predictions = logits.argmax(dim=1)
    counts = torch.zeros(n_classes, n_classes, dtype=torch.long)
    for true, pred in zip(labels.tolist(), predictions.tolist()):
        counts[true, pred] += 1
    total = counts.sum().item()
    observed = counts.trace().item() / total
    expected = (counts.sum(dim=1).double() * counts.sum(dim=0).double()).sum().item() / total ** 2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 0.0
    loss = torch.nn.functional.cross_entropy(logits.float(), labels.long()).item()
    return {"acc": observed, "loss": loss, "kappa": kappa, "macro_f1": macro_f1(counts.numpy())}, counts


def _timing(values, prefix):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {}
    return {f"{prefix}_median": float(np.median(values)), f"{prefix}_p95": float(np.percentile(values, 95)),
            f"{prefix}_mean": float(values.mean()), f"{prefix}_n": int(values.size)}


def _percent(counts):
    counts = torch.as_tensor(counts)
    return (counts.double() / counts.sum(dim=1, keepdim=True).clamp_min(1) * 100).numpy()


def _run_online(model, model_cls, kwargs, trainer, test_loader, config, subject_id, datamodule_cls, gpu=0,
                prefix="", causal="as_training"):
    """Steps 2-4 in the causal stream (see SSMDAN.predict_online).

    Returns (record, logits by name, confusion counts); score keys carry ``prefix``.
    """
    model.to(torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"))
    labels = torch.cat([batch[1] for batch in test_loader])
    n_classes = len(datamodule_cls.class_names)
    tag = "online" + (", causal preprocessing" if causal == "causal" else "")
    record, logits = {}, {}
    if config.get("evaluate_without_im_tta"):
        reference = model_cls(**kwargs)
        reference.load_state_dict(model.state_dict())
        reference.online_window, reference.online_steps = model.online_window, model.online_steps
        reference.to(next(model.parameters()).device)
        reference.trainer = trainer
        no_tta_logits = reference.predict_online(test_loader, adapt=False)
        no_tta, no_tta_counts = _online_scores(no_tta_logits, labels, n_classes)
        record.update({f"{prefix}no_tta_{k}": v for k, v in no_tta.items()})
        record[f"{prefix}no_tta_confusion_counts"] = no_tta_counts.numpy().astype(int).tolist()
        record.update(_timing(reference.online_timing["predict_ms"], "no_tta_online_predict_ms"))
        logits[f"{prefix}no_tta"] = no_tta_logits.numpy()
        print(f"TARGET SUBJECT {subject_id} WITHOUT IM-TTA ({tag}) | acc={no_tta['acc'] * 100:.2f}% | "
              f"kappa={no_tta['kappa']:.4f}", flush=True)
        del reference
        gc.collect()
    _reset_gpu_peak(gpu)
    started = time.time()
    test_logits = model.predict_online(test_loader, adapt=True)
    record[f"{prefix}test_time_s"] = time.time() - started
    record[f"{prefix}stage2_peak_gpu_mb"] = _gpu_peak_mb(gpu)
    test, counts = _online_scores(test_logits, labels, n_classes)
    record.update(_timing(model.online_timing["predict_ms"], "online_predict_ms"))
    record.update(_timing(model.online_timing["update_ms"], "online_update_ms"))
    logits[f"{prefix}test"] = test_logits.numpy()
    record.update({f"{prefix}test_{k}": v for k, v in test.items()})
    record[f"{prefix}confusion_counts"] = counts.numpy().astype(int).tolist()
    print(f"TARGET SUBJECT {subject_id} {datamodule_cls.primary_test_label} ({tag}) | acc={test['acc'] * 100:.2f}% | "
          f"kappa={test['kappa']:.4f} | loss={test['loss']:.4f}", flush=True)
    return record, logits, counts


def _run_joint_online(stage1_state, model_cls, kwargs, trainer, online_loader, config, subject_id,
                      datamodule_cls, gpu, causal, record):
    """``online_eval``: online scoring from the Stage-1 weights of the offline run (same training).

    Adds ``causal_no_tta_*`` (the Stage-1 / source-only model as stored, no IM-TTA, on the online
    trials), ``online_no_tta_*`` and ``online_test_*`` (online IM-TTA) to ``record``; returns logits.
    """
    adaptation = config.get("adaptation_kwargs", {})
    model = model_cls(**kwargs)
    model.load_state_dict(stage1_state)
    model.online_window = int(adaptation.get("online_window", 8))
    model.online_steps = int(adaptation.get("online_steps", 1))
    model.trainer = trainer
    model.to(torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"))
    logits = {}
    if config.get("evaluate_without_im_tta") and hasattr(model, "_inference_domain"):
        # Access group G1 (SSM-DAN) or G0 (source-only) as in the offline no_tta_* score, on the
        # online trials: running statistics of Stage 1, nothing estimated on the evaluation session.
        reference = model_cls(**kwargs)
        reference.load_state_dict(stage1_state)
        reference.to(next(model.parameters()).device)
        reference.trainer = trainer
        reference._inference_domain = "target"
        reference.eval()
        scores = _scores(trainer.test(reference, dataloaders=online_loader, verbose=False)[0])
        scores["macro_f1"] = macro_f1(reference.test_counts.numpy())
        record.update({f"causal_no_tta_{k}": v for k, v in scores.items()})
        record["causal_no_tta_confusion_counts"] = reference.test_counts.numpy().astype(int).tolist()
        logits["causal_no_tta"] = reference.test_logits.numpy()
        print(f"TARGET SUBJECT {subject_id} WITHOUT IM-TTA (Stage 1, {causal} online trials) | "
              f"acc={scores['acc'] * 100:.2f}% | kappa={scores['kappa']:.4f}", flush=True)
        del reference
        gc.collect()
    online_record, online_logits, _ = _run_online(model, model_cls, kwargs, trainer, online_loader, config,
                                                  subject_id, datamodule_cls, gpu, prefix="online_",
                                                  causal=causal)
    record.update(online_record)
    logits.update(online_logits)
    del model
    gc.collect()
    return logits


def _finish_record(record, model, datamodule, datamodule_cls, confusion_pct, metrics, out_dir, subject_id, gpu=0):
    sample_x, _ = datamodule.test_dataset[0]
    shape = (1, *sample_x.shape)
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu}")      # the GPU this fold ran on
        stats = latency_stats(model, shape, device=str(device))
        record.update(gpu_latency_ms=stats["mean"], gpu_latency_median_ms=stats["median"],
                      gpu_latency_p95_ms=stats["p95"], gpu_name=torch.cuda.get_device_name(device))
    stats = latency_stats(model, shape, device="cpu")
    record.update(cpu_latency_ms=stats["mean"], cpu_latency_median_ms=stats["median"],
                  cpu_latency_p95_ms=stats["p95"], cpu_name=_cpu_name(), cpu_threads=torch.get_num_threads())
    macs = count_macs(model, shape)
    record["macs_m"] = None if macs is None else macs / 1e6
    # ru_maxrss is in kB on Linux; the whole process (all folds it has run so far)
    record["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    record["torch_version"] = torch.__version__

    figures = out_dir / "figures"
    plot_confusion_matrix(confusion_pct, save_path=figures / f"S{subject_id:02d}_confusion.png",
                          class_names=datamodule_cls.class_names, title=f"Subject {subject_id}")
    history = metrics.history
    for name in ("loss", "acc"):
        if history[f"train_{name}"] and history[f"val_{name}"]:
            plot_curve(history[f"train_{name}"], history[f"val_{name}"], name.title(), subject_id,
                       figures / f"S{subject_id:02d}_{name}.png")
    record["class_names"] = list(datamodule_cls.class_names)
    return record


def run_baseline_fold(config, subject_id, sessions, gpu=0):
    """RMETNet / T-TIME / BFT (own training loops, no Lightning)."""
    from .baselines import rmetnet, tta

    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    runner = {"rmetnet": rmetnet, "tta": tta}[config["runner"]]
    record = runner.run_fold(config, config["dataset"], subject_id, sessions, device)
    record["subject_id"] = subject_id
    record["class_names"] = list(get_datamodule_cls(config["dataset"]).class_names)
    return record


def plot_baseline_confusion(record, out_dir: Path):
    counts = np.asarray(record["confusion_counts"], dtype=float)
    percent = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None) * 100.0
    plot_confusion_matrix(percent, save_path=out_dir / "figures" / f"S{record['subject_id']:02d}_confusion.png",
                          class_names=record["class_names"], title=f"Subject {record['subject_id']}")
