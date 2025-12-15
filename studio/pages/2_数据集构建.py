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


st.title("数据集构建")
st.markdown("将 `.schem` / Axiom `.bp` 采样为 15×15×15 token 结构，输出 HDF5。")

model_dir = st.text_input("基础模型目录（包含 config.json）", value=str((_root() / "models").resolve()))
inputs = st.text_area("输入路径（每行一个文件或目录，目录会递归扫描）", value="")
output_hdf5 = st.text_input("输出 HDF5 路径", value=str((_root() / "data" / "dataset.h5").resolve()))
dataset_name = st.text_input("数据集名（HDF5 内）", value="custom")
default_data_version = st.number_input("默认 DataVersion（当输入缺失时）", min_value=0, value=0, step=1)
samples_per_file = st.number_input("每个文件采样数量", min_value=1, value=32, step=1)
min_non_air = st.number_input("最小非空气方块数阈值", min_value=0, value=30, step=1)
seed = st.number_input("随机种子", min_value=0, value=0, step=1)
augment_rotations = st.checkbox(
    "四向旋转增强（0/90/180/270°，样本数量×4）",
    value=True,
    help="会在写入 HDF5 前对每个采样 cube 生成 4 个朝向版本，并同步修正带 facing/axis/shape/rotation 等状态的方块 token。",
)
rotation_oov_policy = st.selectbox(
    "旋转 OOV 处理策略",
    options=["error", "keep", "air", "unused_or_air"],
    index=0,
    help="当“旋转后的方块状态”不在基础模型 mapping 中时：error 直接报错（最严格）；keep 保持原 token；air 退化为空气；unused_or_air 使用一个未占用 token 或退化为空气。",
)

if st.button("开始构建数据集", type="primary"):
    run_dir = _new_run_dir("build_dataset")
    _start_job(
        run_dir,
        {
            "job_type": "build_dataset",
            "model_dir": model_dir,
            "inputs": [x.strip() for x in inputs.splitlines() if x.strip()],
            "output_hdf5": output_hdf5,
            "dataset_name": dataset_name,
            "default_data_version": int(default_data_version) if default_data_version > 0 else None,
            "samples_per_file": int(samples_per_file),
            "min_non_air": int(min_non_air),
            "seed": int(seed),
            "augment_rotations": bool(augment_rotations),
            "rotation_oov_policy": str(rotation_oov_policy),
        },
    )
    st.success(f"已启动构建作业：{run_dir.name}")

st.divider()
st.subheader("构建进度 / 状态")

run_dirs = sorted([p for p in _runs_dir().iterdir() if p.is_dir() and p.name.startswith("build_dataset_")])
selected = st.selectbox("选择构建作业", options=["(无)"] + [p.name for p in run_dirs], index=0)
if selected != "(无)":
    run_dir = _runs_dir() / selected
    status_path = run_dir / "status.json"
    progress_path = run_dir / "progress.json"
    error_path = run_dir / "error.json"

    if status_path.exists():
        st.json(json.loads(status_path.read_text(encoding="utf-8")))
    if progress_path.exists():
        p = json.loads(progress_path.read_text(encoding="utf-8"))
        total = int(p.get("total_files") or 0)
        done = int(p.get("processed_files") or 0)
        if total > 0:
            st.progress(min(done / total, 1.0), text=f"{done}/{total} {p.get('current_file') or ''}")
        st.json(p)
    if error_path.exists():
        st.error("作业失败")
        st.json(json.loads(error_path.read_text(encoding="utf-8")))
