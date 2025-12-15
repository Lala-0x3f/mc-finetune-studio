from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


class ModelDownloadError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class DownloadProgress:
    model_id: str
    revision: str | None
    total_files: int
    downloaded_files: int
    current_file: str | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_hf_model_snapshot(
    *,
    model_id: str,
    revision: str | None,
    dest_dir: Path,
    allow_patterns: Iterable[str] | None = None,
    on_progress: Callable[[DownloadProgress], None] | None = None,
) -> Path:
    """
    下载 Hugging Face 模型仓库到本地目录（不依赖 snapshot_download，以便更容易做 GUI 进度条）。

    进度统计以“文件数量”为单位（更稳定、跨平台、易展示）。
    """
    _safe_mkdir(dest_dir)

    api = HfApi()
    try:
        repo_files = api.list_repo_files(repo_id=model_id, revision=revision)
    except Exception as e:  # noqa: BLE001
        raise ModelDownloadError(f"无法获取仓库文件列表: {model_id}@{revision}: {e}") from e

    if allow_patterns is not None:
        import fnmatch

        filtered: list[str] = []
        for f in repo_files:
            if any(fnmatch.fnmatch(f, p) for p in allow_patterns):
                filtered.append(f)
        repo_files = filtered

    total = len(repo_files)
    downloaded = 0
    if on_progress:
        on_progress(
            DownloadProgress(
                model_id=model_id,
                revision=revision,
                total_files=total,
                downloaded_files=downloaded,
            )
        )

    downloaded_paths: list[Path] = []
    for filename in repo_files:
        if on_progress:
            on_progress(
                DownloadProgress(
                    model_id=model_id,
                    revision=revision,
                    total_files=total,
                    downloaded_files=downloaded,
                    current_file=filename,
                )
            )

        try:
            local_path = hf_hub_download(
                repo_id=model_id,
                revision=revision,
                filename=filename,
                local_dir=str(dest_dir),
                local_dir_use_symlinks=False,
            )
        except Exception as e:  # noqa: BLE001
            raise ModelDownloadError(f"下载失败: {filename}: {e}") from e

        downloaded_paths.append(Path(local_path))
        downloaded += 1
        if on_progress:
            on_progress(
                DownloadProgress(
                    model_id=model_id,
                    revision=revision,
                    total_files=total,
                    downloaded_files=downloaded,
                    current_file=filename,
                )
            )

    _write_manifest(
        dest_dir=dest_dir,
        model_id=model_id,
        revision=revision,
        downloaded_paths=downloaded_paths,
    )
    return dest_dir


def _write_manifest(
    *,
    dest_dir: Path,
    model_id: str,
    revision: str | None,
    downloaded_paths: list[Path],
) -> None:
    # 尽量保证可审计：记录每个文件的 sha256（代价是 O(文件大小)）
    # 对于超大权重文件会比较慢，但这是一次性操作，且便于排查“下载损坏/版本不一致”问题。
    files: list[dict[str, Any]] = []
    for path in downloaded_paths:
        rel = path.relative_to(dest_dir)
        files.append(
            {
                "path": rel.as_posix(),
                "size": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )

    manifest = {
        "model_id": model_id,
        "revision": revision,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "platform": os.name,
        "files": files,
    }
    (dest_dir / "mcfs_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_hf_model_config(model_dir: Path) -> dict[str, Any]:
    """
    读取 Hugging Face 模型目录的 `config.json`。
    """
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"未找到 config.json: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def extract_block_str_mapping(config: dict[str, Any]) -> dict[str, int]:
    """
    从 config 中提取 `block_str_mapping`（token 词表）。
    """
    mapping = config.get("block_str_mapping")
    if not isinstance(mapping, dict):
        raise ValueError("config.json 缺少 block_str_mapping（或类型不正确）")

    normalized: dict[str, int] = {}
    for k, v in mapping.items():
        if not isinstance(k, str) or not isinstance(v, int):
            raise ValueError("block_str_mapping 必须是 dict[str,int]")
        normalized[k] = v
    return normalized

