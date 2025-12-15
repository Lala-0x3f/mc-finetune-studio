from __future__ import annotations

import argparse
import json
import platform
import traceback
from pathlib import Path

from mc_finetune_studio.jobs.schemas import BuildDatasetJob, DownloadModelJob, FinetuneJob, Job


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MCFS 作业执行器")
    p.add_argument("--job", required=True, help="job.json 路径")
    return p


def _write_status(run_dir: Path, status: str, detail: str | None = None) -> None:
    payload = {"status": status}
    if detail:
        payload["detail"] = detail
    (run_dir / "status.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_error(run_dir: Path, exc: BaseException) -> None:
    payload = {
        "error": str(exc),
        "traceback": traceback.format_exc(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    (run_dir / "error.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = _build_parser().parse_args()
    job_path = Path(args.job)
    job_data = json.loads(job_path.read_text(encoding="utf-8"))

    run_dir = job_path.parent
    _write_status(run_dir, "running")

    try:
        job_type = job_data.get("job_type")
        if job_type == "download_model":
            job = DownloadModelJob.model_validate(job_data)
            _run_download_model(job, run_dir)
        elif job_type == "build_dataset":
            job = BuildDatasetJob.model_validate(job_data)
            _run_build_dataset(job, run_dir)
        elif job_type == "finetune":
            job = FinetuneJob.model_validate(job_data)
            _run_finetune(job, run_dir)
        else:
            raise ValueError(f"未知 job_type: {job_type}")
    except Exception as e:  # noqa: BLE001
        _write_error(run_dir, e)
        _write_status(run_dir, "failed", detail=str(e))
        raise
    else:
        _write_status(run_dir, "succeeded")


def _run_download_model(job: DownloadModelJob, run_dir: Path) -> None:
    from mc_finetune_studio.hf.download import download_hf_model_snapshot

    dest_dir = Path(job.dest_dir)

    def _on_progress(p):
        payload = {
            "total_files": p.total_files,
            "downloaded_files": p.downloaded_files,
            "current_file": p.current_file,
            "model_id": p.model_id,
            "revision": p.revision,
        }
        (run_dir / "progress.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    download_hf_model_snapshot(
        model_id=job.model_id,
        revision=job.revision,
        dest_dir=dest_dir,
        on_progress=_on_progress,
    )


def _run_build_dataset(job: BuildDatasetJob, run_dir: Path) -> None:
    from mc_finetune_studio.dataset.builder import BuildOptions, build_hdf5_dataset

    inputs: list[Path] = []
    for raw in job.inputs:
        p = Path(raw)
        if p.is_dir():
            inputs.extend([x for x in p.rglob("*") if x.suffix.lower() in {".schem", ".bp"}])
        else:
            inputs.append(p)

    opts = BuildOptions(
        samples_per_file=job.samples_per_file,
        min_non_air_blocks=job.min_non_air,
        seed=job.seed,
        augment_rotations=bool(job.augment_rotations),
        rotation_oov_policy=str(job.rotation_oov_policy),
    )

    def _on_progress(p):
        (run_dir / "progress.json").write_text(
            json.dumps(
                {
                    "total_files": p.total_files,
                    "processed_files": p.processed_files,
                    "current_file": p.current_file,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    build_hdf5_dataset(
        input_paths=inputs,
        output_hdf5=Path(job.output_hdf5),
        model_dir=Path(job.model_dir),
        dataset_name=job.dataset_name,
        options=opts,
        default_data_version=job.default_data_version,
        on_progress=_on_progress,
    )


def _run_finetune(job: FinetuneJob, run_dir: Path) -> None:
    from mc_finetune_studio.train.lightning_module import FinetuneOptions
    from mc_finetune_studio.train.run import run_finetune

    run_finetune(
        base_model_dir=Path(job.base_model_dir),
        dataset_hdf5=Path(job.dataset_hdf5),
        dataset_name=job.dataset_name,
        output_dir=Path(job.output_dir),
        options=FinetuneOptions(
            learning_rate=job.lr,
            weight_decay=job.weight_decay,
        ),
        max_epochs=job.epochs,
        batch_size=job.batch_size,
        num_workers=job.num_workers,
        device=job.device,
        precision=job.precision,
    )


if __name__ == "__main__":
    main()
