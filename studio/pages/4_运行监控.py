from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from mc_finetune_studio.system_info import get_system_info


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _runs_dir() -> Path:
    d = _root() / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _find_tb_logdir(run_dir: Path) -> Path | None:
    # TensorBoardLogger 默认输出: tb/finetune/version_0/
    cand = run_dir / "tb"
    if not cand.exists():
        return None
    # 找到最深的 events 文件目录
    for p in cand.rglob("events.out.tfevents*"):
        return p.parent
    return None


def _load_scalars(logdir: Path, tags: list[str]) -> dict[str, list[tuple[int, float]]]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return {}

    ea = EventAccumulator(str(logdir))
    ea.Reload()
    out: dict[str, list[tuple[int, float]]] = {}
    for tag in tags:
        if tag not in ea.Tags().get("scalars", []):
            continue
        out[tag] = [(e.step, float(e.value)) for e in ea.Scalars(tag)]
    return out


st.title("运行监控")

with st.expander("系统信息（GPU/CUDA/Torch）", expanded=False):
    st.json(get_system_info())

run_dirs = sorted([p for p in _runs_dir().iterdir() if p.is_dir()])
selected = st.selectbox("选择作业目录", options=["(无)"] + [p.name for p in run_dirs], index=0)
if selected == "(无)":
    st.stop()

run_dir = _runs_dir() / selected
st.caption(str(run_dir))

status = _read_json(run_dir / "status.json")
job = _read_json(run_dir / "job.json")
progress = _read_json(run_dir / "progress.json")
error = _read_json(run_dir / "error.json")

cols = st.columns(2)
with cols[0]:
    st.subheader("状态")
    if status:
        st.json(status)
    if progress:
        st.subheader("进度")
        st.json(progress)
        # 简易进度条：优先识别两种格式
        if isinstance(progress, dict) and "downloaded_files" in progress and "total_files" in progress:
            total = int(progress.get("total_files") or 0)
            done = int(progress.get("downloaded_files") or 0)
            if total > 0:
                st.progress(min(done / total, 1.0), text=f"{done}/{total}")
        if isinstance(progress, dict) and "processed_files" in progress and "total_files" in progress:
            total = int(progress.get("total_files") or 0)
            done = int(progress.get("processed_files") or 0)
            if total > 0:
                st.progress(min(done / total, 1.0), text=f"{done}/{total}")
        if isinstance(progress, dict) and "global_step" in progress and progress.get("estimated_total_steps"):
            total = int(progress["estimated_total_steps"])
            done = int(progress["global_step"])
            if total > 0:
                st.progress(min(done / total, 1.0), text=f"{done}/{total} steps")

with cols[1]:
    st.subheader("作业配置")
    if job:
        st.json(job)

if error:
    st.error("错误报告")
    st.json(error)

st.divider()
st.subheader("训练曲线（TensorBoard）")
logdir = _find_tb_logdir(run_dir)
if logdir is None:
    st.info("未找到 TensorBoard events 文件。")
else:
    scalars = _load_scalars(logdir, tags=["train_loss", "val_loss", "train_perplexity", "val_perplexity"])
    if not scalars:
        st.info("未读取到标量（请确认已安装 tensorboard 且训练产生了日志）。")
    else:
        for tag, pts in scalars.items():
            st.line_chart({tag: [v for _, v in pts]})
