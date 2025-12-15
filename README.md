# MC Finetune Studio（Minecraft 建筑补全模型微调工作台）

本仓库专注于对 `mmmfrieddough/minecraft-schematic-generator` 官方基础模型进行本地微调，并提供带 GUI 的可视化工作流（数据导入、采样、训练、进度与指标图表、错误报告）。

## 功能目标

- 支持输入：
  - `.schem`（Sponge Schematic / WorldEdit 常见格式）
  - Axiom 导出的 `.bp`（Blueprint，包含分区 BlockStates 与额外元数据）
- 自动从 Hugging Face 下载官方基础模型（可选 Iron / Diamond 或指定 revision）
- 将大体量建筑结构采样为训练样本（默认 15×15×15），构建 HDF5 数据集（默认启用四向旋转增强：0/90/180/270°，样本数量×4）
- 基于 PyTorch Lightning 进行微调训练，输出本地 checkpoint / Hugging Face 兼容目录
- 本地 GUI：
  - 任务/作业列表、进度条、可取消
  - 训练曲线/学习率/系统资源图表（本地读取，不上传远端）
  - 失败作业的错误报告（traceback、环境信息、配置快照）

## 快速开始（开发模式）

1) 创建虚拟环境并安装依赖（Python 3.10+）：

```powershell
cd e:\pr-建筑补全\mc-finetune-studio
python -m venv .venv
.venv\Scripts\pip install -U pip
```

### CUDA 加速（推荐）

本项目默认在 **CUDA 可用时优先用 GPU**。在 Windows 上，`pip install torch` 往往会装到 CPU 版，因此需要手动安装 CUDA 版 PyTorch。

本机检测结果（示例）可用 `nvidia-smi` 查看：

- Driver Version / CUDA Version：见 `nvidia-smi` 顶部一行

推荐安装方式（以 cu124 为例，适用于较新的驱动；你也可以改成 cu121）：

```powershell
cd e:\pr-建筑补全\mc-finetune-studio
.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cu124 torch
```

如果你只想用 CPU：

```powershell
.venv\Scripts\pip install torch
```

然后安装本项目依赖：

```powershell
.venv\Scripts\pip install -e ".[all]"
```

安装后确认：

```powershell
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
mcfs system-info
```

2) 启动 GUI：

```powershell
.venv\Scripts\streamlit run studio\Home.py
```

## CLI（可选）

除 GUI 外，也可以用 `mcfs` 直接跑：

```powershell
mcfs download-model --model-id mmmfrieddough/minecraft-schematic-generator-diamond
mcfs build-dataset --model-dir .\\models\\mmmfrieddough__minecraft-schematic-generator-diamond --inputs E:\\your_schems --output .\\data\\dataset.h5 --default-data-version <DataVersion>
mcfs finetune --base-model-dir .\\models\\mmmfrieddough__minecraft-schematic-generator-diamond --dataset-hdf5 .\\data\\dataset.h5 --output-dir .\\runs\\finetune_manual --device cuda
```

补充说明（数据增强）：
- `build-dataset` 默认会把每个采样到的 15³ cube 扩展成 4 个 y 轴朝向版本（0/90/180/270°），因此写入 HDF5 的样本数量会变为 `samples_per_file * 4`。
- 可用 `--no-augment-rotations` 关闭；`--rotation-oov-policy` 可控制“旋转后 blockstate 不在 mapping 中”时的处理策略（默认 `error`）。

## DataVersion（重要）

本项目需要 `DataVersion`（Axiom/Craftpilot 使用的保存版本号，int）来进行跨版本方块翻译。

- Axiom `.bp` 内通常包含 `DataVersion`，可自动读取
- `.schem` 是否包含 `DataVersion` 取决于导出工具：若缺失请在构建数据集时提供 `--default-data-version`

如果你不确定某个版本的 `DataVersion`，推荐：
- 在对应版本的 Minecraft 中创建世界并查看 `level.dat` 的 `DataVersion`
- 或在 Craftpilot Mod 的请求中打印 `Reference.MC_DATA_VERSION`

## 目录结构

- `src/mc_finetune_studio/`：核心库（模型下载、格式解析、数据集、训练、作业管理）
- `studio/`：Streamlit GUI
- `runs/`：运行产生的作业目录（日志、指标、错误报告、checkpoint）

## 关于 Axiom `.bp`（Blueprint）格式

本项目基于 `E:\反编译\axiom_work_5.1.1` 中的 `BlueprintIo` 反汇编信息实现 `.bp` 解析：

- 文件头包含固定魔数与多个长度前缀段
- 主体 NBT 中包含 `DataVersion`、`BlockRegion`（按 16³ 分区的 `BlockStates` 调色板容器）等字段

由于 `.bp` 内部使用 Minecraft 的 paletted container 打包方式，本项目实现了对应的解码器用于还原为稠密 3D 方块数组。

更详细的格式记录见：`docs/axiom_bp_format.md`
