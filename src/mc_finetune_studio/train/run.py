from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from mc_finetune_studio.model import TransformerMinecraftStructureGenerator

from .hdf5_dataset import Hdf5Split, Hdf5StructuresDataset
from .lightning_module import FinetuneLightningModule, FinetuneOptions
from .progress_callback import JsonProgressCallback


def _resolve_device(device: str) -> str:
    """
    将用户输入的 device 规范化为 "cpu" / "cuda"。
    """

    d = (device or "auto").strip().lower()
    if d in {"auto", "default"}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d in {"cpu"}:
        return "cpu"
    if d in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "未检测到可用的 CUDA（torch.cuda.is_available()=False）。\n"
                "请确认：\n"
                "1) 已安装 CUDA 版 PyTorch（例如 torch==*+cu124）\n"
                "2) NVIDIA 驱动正常（nvidia-smi 可运行）\n"
                "3) 当前在同一个 venv 里运行 mcfs/GUI"
            )
        return "cuda"
    raise ValueError(f"不支持的 device: {device}（可选: auto/cpu/cuda）")


def _resolve_precision(device: str, precision: str) -> str:
    """
    Lightning 的 precision 允许是 int 或字符串，这里统一输出字符串：
    - CUDA 默认 16-mixed
    - CPU 默认 32-true
    """

    p = (precision or "auto").strip().lower()
    if p in {"auto", "default"}:
        return "16-mixed" if device == "cuda" else "32-true"
    if p in {"32", "32-true", "fp32"}:
        return "32-true"
    if p in {"16", "16-mixed", "fp16"}:
        return "16-mixed"
    raise ValueError(f"不支持的 precision: {precision}（可选: auto/32/16-mixed）")


def run_finetune(
    *,
    base_model_dir: Path,
    dataset_hdf5: Path,
    dataset_name: str,
    output_dir: Path,
    options: FinetuneOptions,
    max_epochs: int = 1,
    batch_size: int = 32,
    num_workers: int = 0,
    device: str = "auto",
    precision: str = "auto",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = _resolve_device(device)
    resolved_precision = _resolve_precision(resolved_device, precision)

    # 模型先加载到 CPU 更稳（避免加载阶段占用 GPU），Lightning 会在 fit 时自动搬运到目标设备。
    model = TransformerMinecraftStructureGenerator.from_pretrained(base_model_dir, map_location="cpu")
    lightning_module = FinetuneLightningModule(model, options=options)

    train_ds = Hdf5StructuresDataset(
        Hdf5Split(file_path=dataset_hdf5, split="train", dataset_name=dataset_name)
    )
    val_ds = Hdf5StructuresDataset(
        Hdf5Split(file_path=dataset_hdf5, split="validation", dataset_name=dataset_name)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=bool(num_workers),
    )
    val_loader = None
    if len(val_ds) > 0:
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=bool(num_workers),
        )

    logger = TensorBoardLogger(save_dir=str(output_dir / "tb"), name="finetune")
    ckpt = ModelCheckpoint(dirpath=str(output_dir / "checkpoints"), save_last=True)
    lr_mon = LearningRateMonitor(logging_interval="step")
    prog = JsonProgressCallback(
        output_dir / "progress.json",
        static_info={
            "requested_device": str(device),
            "resolved_device": resolved_device,
            "precision": str(resolved_precision),
            "torch_version": getattr(torch, "__version__", None),
            "torch_cuda": getattr(torch.version, "cuda", None),
            "cuda_device_name": torch.cuda.get_device_name(0) if resolved_device == "cuda" else None,
        },
    )

    trainer = L.Trainer(
        max_epochs=max_epochs,
        logger=logger,
        callbacks=[ckpt, lr_mon, prog],
        log_every_n_steps=10,
        accelerator="gpu" if resolved_device == "cuda" else "cpu",
        devices=1,
        precision=resolved_precision,
    )
    trainer.fit(lightning_module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    exported = output_dir / "exported_model"
    lightning_module.model.save_pretrained(exported)
    (output_dir / "finetune_options.json").write_text(
        json.dumps(dataclasses.asdict(options), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return exported
