from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _runs_dir() -> Path:
    d = _root() / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _models_dir() -> Path:
    d = _root() / "models"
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


st.title("模型管理")

st.markdown("下载官方基础模型到本地 `models/`，并展示 `config.json` 摘要。")

model_id = st.text_input(
    "Hugging Face 模型 ID",
    value="mmmfrieddough/minecraft-schematic-generator-diamond",
)
revision = st.text_input("Revision（可选）", value="")

col1, col2 = st.columns(2)
with col1:
    if st.button("开始下载", type="primary"):
        dest = _models_dir() / model_id.replace("/", "__")
        run_dir = _new_run_dir("download_model")
        _start_job(
            run_dir,
            {
                "job_type": "download_model",
                "model_id": model_id,
                "revision": revision or None,
                "dest_dir": str(dest),
            },
        )
        st.success(f"已启动下载作业：{run_dir.name}")

with col2:
    st.write("本地模型目录：", str(_models_dir()))

st.divider()
st.subheader("下载进度 / 状态")

run_dirs = sorted([p for p in _runs_dir().iterdir() if p.is_dir() and p.name.startswith("download_model_")])
selected = st.selectbox("选择下载作业", options=["(无)"] + [p.name for p in run_dirs], index=0)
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
        done = int(p.get("downloaded_files") or 0)
        if total > 0:
            st.progress(min(done / total, 1.0), text=f"{done}/{total} {p.get('current_file') or ''}")
        st.json(p)
    if error_path.exists():
        st.error("作业失败")
        st.json(json.loads(error_path.read_text(encoding="utf-8")))

    st.caption("提示：点击浏览器刷新可更新进度。")

