from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np


class SchemError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class SchemVolume:
    """
    `.schem` 解析结果。

    blocks: [z,y,x] 的 palette index 数组（int）
    palette: index -> versioned blockstate string（例如 minecraft:stone[facing=north]）
    """

    blocks: np.ndarray
    palette: dict[int, str]
    data_version: int | None = None


def load_schem(path: str | Path) -> SchemVolume:
    """
    读取 Sponge `.schem` 文件。

    依赖 `schempy`（可通过 `pip install -e ".[schem]"` 安装）。
    """
    try:
        from schempy import Schematic
    except Exception as e:  # noqa: BLE001
        raise SchemError("缺少 schempy 依赖，请安装: pip install -e \".[schem]\"") from e

    path = Path(path)
    try:
        schematic = Schematic.from_file(path)
    except Exception as e:  # noqa: BLE001
        raise SchemError(f"读取 schem 失败: {path}: {e}") from e

    raw_block_data = schematic.get_raw_block_data()
    # 与上游保持一致：swapaxes(0,1) 以得到 [z,y,x] 形状
    blocks = np.swapaxes(np.array(raw_block_data), 0, 1)

    palette: dict[int, str] = {}
    for block, index in schematic.get_block_palette().items():
        palette[int(index)] = str(block)

    data_version = _try_read_data_version_from_nbt(path)
    return SchemVolume(blocks=blocks, palette=palette, data_version=data_version)


def _try_read_data_version_from_nbt(path: Path) -> int | None:
    """
    `.schem` 可能包含 DataVersion（取决于导出工具）。
    这里做轻量尝试：用本项目的 NBT 解析器读取根 compound 并获取 DataVersion。
    """
    try:
        import gzip
        import io

        from mc_finetune_studio.nbt import read_nbt_root

        data = path.read_bytes()
        # sponge schem 通常为 gzip 压缩 NBT
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gf:
            root = read_nbt_root(gf)
        dv = root.value.get("DataVersion")
        return int(dv) if isinstance(dv, int) else None
    except Exception:  # noqa: BLE001
        return None

