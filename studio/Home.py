from __future__ import annotations

from pathlib import Path

import streamlit as st


st.set_page_config(page_title="MC Finetune Studio", layout="wide")

st.title("MC Finetune Studio")
st.write(
    "这是一个本地微调工作台：下载官方基础模型、导入 `.schem` / Axiom `.bp`、采样构建数据集、微调训练、查看进度与图表。"
)

root = Path(__file__).resolve().parents[1]
st.caption(f"工作目录: {root}")
st.caption("请从左侧页面进入：模型管理 → 数据集构建 → 微调训练 → 运行监控")

