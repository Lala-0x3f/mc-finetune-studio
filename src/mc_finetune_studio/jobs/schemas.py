from __future__ import annotations

from pydantic import BaseModel, Field


class DownloadModelJob(BaseModel):
    job_type: str = Field(default="download_model", frozen=True)
    model_id: str
    revision: str | None = None
    dest_dir: str


class BuildDatasetJob(BaseModel):
    job_type: str = Field(default="build_dataset", frozen=True)
    model_dir: str
    inputs: list[str]
    output_hdf5: str
    dataset_name: str = "custom"
    default_data_version: int | None = None
    samples_per_file: int = 32
    min_non_air: int = 30
    seed: int = 0
    augment_rotations: bool = True
    rotation_oov_policy: str = "error"


class FinetuneJob(BaseModel):
    job_type: str = Field(default="finetune", frozen=True)
    base_model_dir: str
    dataset_hdf5: str
    dataset_name: str = "custom"
    output_dir: str
    epochs: int = 1
    batch_size: int = 32
    num_workers: int = 0
    lr: float = 1e-5
    weight_decay: float = 0.01
    device: str = "auto"
    precision: str = "auto"


Job = DownloadModelJob | BuildDatasetJob | FinetuneJob
