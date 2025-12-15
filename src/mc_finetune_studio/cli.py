from __future__ import annotations

import argparse
import json
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mcfs", description="MC Finetune Studio 命令行工具")
    sub = parser.add_subparsers(dest="cmd", required=False)

    parser.add_argument("--version", action="store_true", help="打印版本号并退出")

    dl = sub.add_parser("download-model", help="下载 Hugging Face 模型到本地目录")
    dl.add_argument(
        "--model-id",
        required=True,
        help="例如: mmmfrieddough/minecraft-schematic-generator-diamond",
    )
    dl.add_argument("--revision", default=None, help="可选：tag/commit")
    dl.add_argument(
        "--dest",
        default=str(Path("models").absolute()),
        help="本地目录（默认: ./models）",
    )

    info = sub.add_parser("print-model-config", help="打印本地模型目录的 config.json 摘要")
    info.add_argument("--model-dir", required=True, help="本地模型目录（包含 config.json）")

    ds = sub.add_parser("build-dataset", help="导入 .schem/.bp 并构建 HDF5 数据集")
    ds.add_argument("--model-dir", required=True, help="本地基础模型目录（包含 config.json）")
    ds.add_argument("--inputs", nargs="+", required=True, help="输入文件或目录（支持递归）")
    ds.add_argument("--output", required=True, help="输出 HDF5 路径")
    ds.add_argument("--dataset-name", default="custom", help="HDF5 内的数据集名")
    ds.add_argument(
        "--default-data-version",
        type=int,
        default=None,
        help="当输入文件缺少 DataVersion 时使用（Axiom/Craftpilot 使用的 int）",
    )
    ds.add_argument("--samples-per-file", type=int, default=32)
    ds.add_argument("--min-non-air", type=int, default=30)
    ds.add_argument("--seed", type=int, default=0)
    ds.add_argument(
        "--augment-rotations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="为每个采样 cube 生成 4 个 y 轴朝向版本（0/90/180/270°），会将样本数量×4",
    )
    ds.add_argument(
        "--rotation-oov-policy",
        default="error",
        choices=["error", "keep", "air", "unused_or_air"],
        help="旋转后方块状态不在基础模型 mapping 中时的处理策略（默认 error 保证语义严格正确）",
    )

    si = sub.add_parser("system-info", help="打印 torch/CUDA/GPU 信息（用于确认是否已启用 CUDA 加速）")
    si.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    ft = sub.add_parser("finetune", help="基于 HDF5 数据集对基础模型进行微调")
    ft.add_argument("--base-model-dir", required=True, help="本地基础模型目录")
    ft.add_argument("--dataset-hdf5", required=True, help="HDF5 数据集路径")
    ft.add_argument("--dataset-name", default="custom", help="HDF5 内的数据集名")
    ft.add_argument("--output-dir", required=True, help="输出目录（日志/ckpt/导出模型）")
    ft.add_argument("--epochs", type=int, default=1)
    ft.add_argument("--batch-size", type=int, default=32)
    ft.add_argument("--num-workers", type=int, default=0)
    ft.add_argument("--lr", type=float, default=1e-5)
    ft.add_argument("--weight-decay", type=float, default=0.01)
    ft.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="训练设备：auto 表示优先使用 CUDA（若可用）",
    )
    ft.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "32", "16-mixed"],
        help="训练精度：auto 表示 CUDA 用 16-mixed，CPU 用 32",
    )
    return parser


def app() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.version:
        from mc_finetune_studio import __version__

        print(__version__)
        return
    if args.cmd == "download-model":
        from mc_finetune_studio.hf.download import download_hf_model_snapshot

        dest_dir = Path(args.dest) / args.model_id.replace("/", "__")
        print(f"下载到: {dest_dir}")

        def _on_progress(p):
            if p.total_files <= 0:
                return
            suffix = f" ({p.current_file})" if p.current_file else ""
            print(f"[{p.downloaded_files}/{p.total_files}] {p.model_id}{suffix}")

        download_hf_model_snapshot(
            model_id=args.model_id,
            revision=args.revision,
            dest_dir=dest_dir,
            on_progress=_on_progress,
        )
        print("完成")
        return

    if args.cmd == "print-model-config":
        from mc_finetune_studio.hf.download import extract_block_str_mapping, read_hf_model_config

        model_dir = Path(args.model_dir)
        cfg = read_hf_model_config(model_dir)
        mapping = extract_block_str_mapping(cfg)
        print(
            {
                "architectures": cfg.get("architectures"),
                "num_classes": cfg.get("num_classes"),
                "max_structure_size": cfg.get("max_structure_size"),
                "mapping_size": len(mapping),
            }
        )
        return

    if args.cmd == "build-dataset":
        from mc_finetune_studio.dataset.builder import BuildOptions, build_hdf5_dataset

        input_paths: list[Path] = []
        for raw in args.inputs:
            p = Path(raw)
            if p.is_dir():
                input_paths.extend([x for x in p.rglob("*") if x.suffix.lower() in {".schem", ".bp"}])
            else:
                input_paths.append(p)

        output = Path(args.output)
        model_dir = Path(args.model_dir)
        opts = BuildOptions(
            samples_per_file=int(args.samples_per_file),
            min_non_air_blocks=int(args.min_non_air),
            seed=int(args.seed),
            augment_rotations=bool(args.augment_rotations),
            rotation_oov_policy=str(args.rotation_oov_policy),
        )
        build_hdf5_dataset(
            input_paths=input_paths,
            output_hdf5=output,
            model_dir=model_dir,
            dataset_name=str(args.dataset_name),
            options=opts,
            default_data_version=args.default_data_version,
        )
        print(f"完成: {output}")
        return

    if args.cmd == "system-info":
        from mc_finetune_studio.system_info import get_system_info

        info = get_system_info()
        if args.json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            # 兼容在 Windows 控制台下直观看
            print(f"torch: {info['torch'].get('version')}")
            print(f"torch.cuda.is_available: {info['torch'].get('cuda_available')}")
            print(f"torch.version.cuda: {info['torch'].get('torch_cuda')}")
            if info.get("nvidia_smi"):
                ns = info["nvidia_smi"]
                print(f"nvidia-smi: driver={ns.get('driver_version')} cuda={ns.get('cuda_version')}")
                print(f"gpu: {ns.get('gpu_name')} mem={ns.get('memory_used_mb')}/{ns.get('memory_total_mb')}MB util={ns.get('utilization_gpu_pct')}%")
        return

    if args.cmd == "finetune":
        from mc_finetune_studio.train.lightning_module import FinetuneOptions
        from mc_finetune_studio.train.run import run_finetune

        exported = run_finetune(
            base_model_dir=Path(args.base_model_dir),
            dataset_hdf5=Path(args.dataset_hdf5),
            dataset_name=str(args.dataset_name),
            output_dir=Path(args.output_dir),
            options=FinetuneOptions(
                learning_rate=float(args.lr),
                weight_decay=float(args.weight_decay),
            ),
            max_epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            device=str(args.device),
            precision=str(args.precision),
        )
        print(f"导出完成: {exported}")
        return
    parser.print_help()
