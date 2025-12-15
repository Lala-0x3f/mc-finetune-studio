# Axiom `.bp`（Blueprint）格式记录（面向实现）

本文件用于记录 `.bp` 的读取证据与实现要点，便于长期维护与审计。

## 证据来源

来源：`E:\反编译\axiom_work_5.1.1` 中的 class 文件，通过 `javap -c` 查看字节码指令。

关键类：
- `com.moulberry.axiom.blueprint.BlueprintIo`
- `com.moulberry.axiom.blueprint.BlueprintHeader`

## 文件结构（大端序）

`BlueprintIo.readRawBlueprint(InputStream)` 的字节码显示该格式为“多段长度前缀 + NBT”：

1. `int magic`：固定魔数 `182827830`
2. `int header_len`：header NBT 的字节长度
3. `bytes[header_len] header_nbt`：未压缩 NBT（root compound）
4. `int thumbnail_len`
5. `bytes[thumbnail_len] thumbnail_bytes`：图片字节（PNG）
6. `int data_len`
7. `bytes[data_len] blueprint_nbt`：NBT（Axiom 写入时使用 `NbtIo.write(CompoundTag, OutputStream)` 形态，常见实现为 gzip 压缩；本仓库实现已做“先尝试未压缩，再尝试 gzip 解压”的容错）

## header_nbt 字段

`BlueprintHeader.load(CompoundTag)` 读取以下字段：
- `Version`（int）
- `Name`（string）
- `Author`（string）
- `Tags`（list[string]）
- `ThumbnailYaw`（float）
- `ThumbnailPitch`（float）
- `LockedThumbnail`（bool）
- `BlockCount`（int）
- `ContainsAir`（bool）

## blueprint_nbt 字段（与训练相关）

`BlueprintIo.readRawBlueprint` 读取并使用：
- `DataVersion`（int，缺失时使用运行时 DATA_VERSION）
- `BlockRegion`（list[compound]）
- `BlockEntities`（list[compound]）
- `Entities`（list[compound]）

其中 `BlockRegion` 的每个元素包含：
- `X`,`Y`,`Z`（int）：16³ 分区坐标
- `BlockStates`（compound）：paletted container（类似 vanilla chunk section 的 `block_states`）

## paletted container（BlockStates）解码要点

`BlueprintIo.readBlocks` 的逻辑为：
- 读取 `BlockStates` compound，并通过 DFU 更新到目标数据版本
- 使用 Codec 解析成 `PalettedContainer<BlockState>`
- 之后在 `createFromRaw` 中对每个 16³ 分区遍历 local (x,y,z) 调用 `get(x,y,z)`

本仓库的 Python 解码实现遵循 vanilla chunk section 的常见索引顺序：
`index = x | (z << 4) | (y << 8)`，并按该顺序从 `data`（LongArray）中解包 bits。
