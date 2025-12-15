from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np

from mc_finetune_studio.formats.axiom_bp import AXIOM_BP_MAGIC, load_axiom_bp
from mc_finetune_studio.nbt import read_nbt_root_from_bytes


def _w_u8(x: int) -> bytes:
    return struct.pack(">B", x)


def _w_i16(x: int) -> bytes:
    return struct.pack(">h", x)


def _w_i32(x: int) -> bytes:
    return struct.pack(">i", x)


def _w_i64(x: int) -> bytes:
    return struct.pack(">q", x)


def _w_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return _w_i16(len(b)) + b


def _tag(tag_type: int, name: str, payload: bytes) -> bytes:
    return _w_u8(tag_type) + _w_string(name) + payload


def _compound(payload_tags: list[bytes]) -> bytes:
    return b"".join(payload_tags) + b"\x00"


def _list(child_type: int, items: list[bytes]) -> bytes:
    return _w_u8(child_type) + _w_i32(len(items)) + b"".join(items)


def _int_tag(name: str, value: int) -> bytes:
    return _tag(3, name, _w_i32(value))


def _string_tag(name: str, value: str) -> bytes:
    return _tag(8, name, _w_string(value))


def _long_array_tag(name: str, values: list[int]) -> bytes:
    return _tag(12, name, _w_i32(len(values)) + b"".join(_w_i64(v) for v in values))


def _compound_tag(name: str, value_tags: list[bytes]) -> bytes:
    return _tag(10, name, _compound(value_tags))


def _list_tag(name: str, child_type: int, items: list[bytes]) -> bytes:
    return _tag(9, name, _list(child_type, items))


def _root_compound(name: str, tags: list[bytes]) -> bytes:
    return _w_u8(10) + _w_string(name) + _compound(tags)


def test_nbt_roundtrip_minimal_parse():
    # root compound: {Answer: 42, Name: "abc"}
    data = _root_compound("root", [_int_tag("Answer", 42), _string_tag("Name", "abc")])
    root = read_nbt_root_from_bytes(data)
    assert root.name == "root"
    assert root.value["Answer"] == 42
    assert root.value["Name"] == "abc"


def test_axiom_bp_minimal_decode(tmp_path: Path):
    # header_nbt
    header_nbt = _root_compound(
        "header",
        [
            _string_tag("Name", "t"),
            _string_tag("Author", "a"),
            _list_tag("Tags", 8, [_w_string("x")]),
            _int_tag("BlockCount", 1),
            _tag(1, "ContainsAir", struct.pack(">b", 1)),
        ],
    )

    # blueprint_nbt: one section 16^3, palette=[air,stone], set one voxel at (x=1,y=0,z=0) to stone
    palette_entry_air = _compound([_string_tag("Name", "minecraft:air")])
    palette_entry_stone = _compound([_string_tag("Name", "minecraft:stone")])
    palette_tag = _list_tag("palette", 10, [palette_entry_air, palette_entry_stone])

    bits = 4
    long_count = (4096 * bits + 63) // 64
    data_longs = [0] * long_count
    # index = x | (z<<4) | (y<<8); (1,0,0) => 1, bitIndex=4
    data_longs[0] = 1 << 4
    data_tag = _long_array_tag("data", data_longs)

    block_states = _compound_tag("BlockStates", [palette_tag, data_tag])
    section = _compound(
        [
            _int_tag("X", 0),
            _int_tag("Y", 0),
            _int_tag("Z", 0),
            block_states,
        ]
    )
    block_region = _list_tag("BlockRegion", 10, [section])
    blueprint_nbt = _root_compound("bp", [_int_tag("DataVersion", 1), block_region])

    bp_bytes = (
        _w_i32(AXIOM_BP_MAGIC)
        + _w_i32(len(header_nbt))
        + header_nbt
        + _w_i32(0)
        + b""
        + _w_i32(len(blueprint_nbt))
        + blueprint_nbt
    )
    bp_path = tmp_path / "t.bp"
    bp_path.write_bytes(bp_bytes)

    vol = load_axiom_bp(bp_path)
    assert vol.blocks.shape == (16, 16, 16)
    assert vol.blocks[0, 0, 1] == "minecraft:stone"
    # 其它位置默认 air
    assert vol.blocks[0, 0, 0] == "minecraft:air"

