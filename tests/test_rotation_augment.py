from __future__ import annotations

import numpy as np

from mc_finetune_studio.dataset.rotation_augment import (
    build_rotation_luts,
    rotate_structure_tokens_y,
    rotate_universal_blockstate_str,
)
from mc_finetune_studio.tokenizer.block_token_mapper import DictBlockTokenMapper


def test_rotate_universal_blockstate_str_basic_properties():
    assert (
        rotate_universal_blockstate_str(
            "universal_minecraft:oak_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]",
            k=1,
        )
        == "universal_minecraft:oak_stairs[facing=west,half=bottom,shape=straight,waterlogged=false]"
    )
    assert (
        rotate_universal_blockstate_str("universal_minecraft:oak_log[axis=x]", k=1)
        == "universal_minecraft:oak_log[axis=z]"
    )
    assert (
        rotate_universal_blockstate_str("universal_minecraft:oak_log[axis=x]", k=2)
        == "universal_minecraft:oak_log[axis=x]"
    )


def test_rotate_universal_blockstate_str_rail_shape_and_rotation_and_sides():
    assert (
        rotate_universal_blockstate_str("universal_minecraft:rail[shape=north_south]", k=1)
        == "universal_minecraft:rail[shape=east_west]"
    )
    assert (
        rotate_universal_blockstate_str("universal_minecraft:rail[shape=ascending_north]", k=1)
        == "universal_minecraft:rail[shape=ascending_west]"
    )
    assert (
        rotate_universal_blockstate_str("universal_minecraft:rail[shape=north_west]", k=1)
        == "universal_minecraft:rail[shape=south_west]"
    )
    assert (
        rotate_universal_blockstate_str("universal_minecraft:stone[rotation=0]", k=1)
        == "universal_minecraft:stone[rotation=12]"
    )
    assert (
        rotate_universal_blockstate_str(
            "universal_minecraft:fence[east=false,north=true,south=false,west=true]",
            k=1,
        )
        == "universal_minecraft:fence[east=false,north=false,south=true,west=true]"
    )


def test_rotation_lut_and_structure_rotation_consistent_with_geometry():
    # 构造一个最小 mapping：只覆盖测试需要的朝向。
    mapping = {
        "universal_minecraft:air": 1,
        "universal_minecraft:oak_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]": 5,
        "universal_minecraft:oak_stairs[facing=west,half=bottom,shape=straight,waterlogged=false]": 6,
        "universal_minecraft:oak_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]": 7,
        "universal_minecraft:oak_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]": 8,
    }
    mapper = DictBlockTokenMapper(mapping, num_classes=64)
    luts = build_rotation_luts(mapper, oov_policy="error")

    # 用 marker 判断 `np.rot90(..., axes=(2,0), k=1)` 的几何旋转方向：
    # 若 NW(z=0,x=0) -> NE(z=0,x=1)，则为“逆时针”，因此 north 应变为 west。
    marker = np.array([[[0, 1]], [[2, 3]]], dtype=np.int32)  # shape=[z,y,x]
    geo = np.rot90(marker, k=1, axes=(2, 0))
    pos0 = tuple(int(x) for x in np.argwhere(geo == 0)[0])
    assert pos0 == (0, 0, 1)  # NW -> NE，确认是逆时针

    # 放一个 north-facing stair，旋转后应变为 west-facing
    cube = np.ones((2, 1, 2), dtype=np.int32)
    cube[0, 0, 0] = 5
    rotated = rotate_structure_tokens_y(cube, k=1, luts=luts)

    nz = np.argwhere(rotated != 1)
    assert nz.shape[0] == 1
    z, y, x = (int(v) for v in nz[0])
    assert rotated[z, y, x] == 6

