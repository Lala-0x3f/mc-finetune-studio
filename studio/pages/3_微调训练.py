from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _runs_dir() -> Path:
    d = _root() / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _new_run_dir(prefix: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _runs_dir() / f"{prefix}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _start_job(run_dir: Path, job: dict) -> None:
    job_path = run_dir / "job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    subprocess.Popen(
        [sys.executable, "-m", "mc_finetune_studio.worker.run_job", "--job", str(job_path)],
        cwd=str(_root()),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform.startswith("win") else 0,
    )


st.title("微调训练")
st.markdown("在本地运行 PyTorch Lightning 微调，输出 checkpoint 与 `exported_model/`。")

base_model_dir = st.text_input("基础模型目录", value=str((_root() / "models").resolve()))
dataset_hdf5 = st.text_input("数据集 HDF5", value=str((_root() / "data" / "dataset.h5").resolve()))
dataset_name = st.text_input("数据集名（HDF5 内）", value="custom")
epochs = st.number_input("Epochs", min_value=1, value=1, step=1)
batch_size = st.number_input("Batch Size", min_value=1, value=32, step=1)
num_workers = st.number_input("DataLoader Workers", min_value=0, value=0, step=1)
lr = st.number_input("Learning Rate", min_value=1e-7, value=1e-5, step=1e-5, format="%.7f")
weight_decay = st.number_input("Weight Decay", min_value=0.0, value=0.01, step=0.01, format="%.4f")

try:
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    st.caption(
        f"当前 PyTorch: {torch.__version__} | CUDA 可用: {cuda_ok} | torch.version.cuda: {torch.version.cuda}"
    )
except Exception:
    cuda_ok = False

device = st.selectbox(
    "训练设备",
    options=["auto", "cuda", "cpu"],
    index=0 if cuda_ok else 2,
    help="auto 表示优先使用 CUDA（若可用）。",
)
precision = st.selectbox(
    "训练精度",
    options=["auto", "16-mixed", "32"],
    index=0,
    help="auto：CUDA 用 16-mixed，CPU 用 32。",
)

if st.button("开始微调", type="primary"):
    run_dir = _new_run_dir("finetune")
    _start_job(
        run_dir,
        {
            "job_type": "finetune",
            "base_model_dir": base_model_dir,
            "dataset_hdf5": dataset_hdf5,
            "dataset_name": dataset_name,
            "output_dir": str(run_dir),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "num_workers": int(num_workers),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "device": str(device),
            "precision": str(precision),
        },
    )
    st.success(f"已启动微调作业：{run_dir.name}")

st.divider()
st.subheader("作业列表")
run_dirs = sorted([p for p in _runs_dir().iterdir() if p.is_dir() and p.name.startswith("finetune_")])
st.write([p.name for p in run_dirs][-20:])
st.caption("微调的实时进度与图表请到“运行监控”页面查看。")
