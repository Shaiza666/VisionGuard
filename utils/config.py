"""Load and validate the VisionGuard YAML configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from data.layout import MVTEC_CATEGORIES
from data.visa import VISA_CATEGORIES


class ConfigError(ValueError):
    """The project configuration cannot be used safely."""


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    num_workers: int
    batch_size: int


@dataclass(frozen=True)
class DataConfig:
    root: Path
    categories: tuple[str, ...]
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    dataset: str = "mvtec"
    mvtec_root: Path | None = None
    visa_root: Path | None = None
    visa_split_csv: str = "split_csv/1cls.csv"


@dataclass(frozen=True)
class ModelConfig:
    backbone: str
    weights: str
    layers: tuple[str, ...]
    neighborhood: int


@dataclass(frozen=True)
class MemoryConfig:
    coreset_ratio: float
    max_bank_size: int
    preselect_max: int
    patches_per_image: int
    query_chunk: int
    bank_chunk: int


@dataclass(frozen=True)
class ScoringConfig:
    score_neighbors: int
    heatmap_smooth_sigma: float


@dataclass(frozen=True)
class EvaluationConfig:
    max_pixels: int
    save_examples: int
    image_threshold: float | None = None
    pro_fpr_limit: float = 0.3
    validation_ratio: float = 0.0
    threshold_policy: str = "validation_max"
    validation_percentile: float = 100.0


@dataclass(frozen=True)
class OutputConfig:
    directory: Path


@dataclass(frozen=True)
class ProjectConfig:
    seed: int
    runtime: RuntimeConfig
    data: DataConfig
    model: ModelConfig
    memory: MemoryConfig
    scoring: ScoringConfig
    evaluation: EvaluationConfig
    output: OutputConfig


def load_config(path: str | Path) -> ProjectConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError("Config file must contain a mapping.")
    return _parse(raw)


def _parse(raw: dict) -> ProjectConfig:
    root = project_root()
    runtime = _section(raw, "runtime")
    data = _section(raw, "data")
    model = _section(raw, "model")
    memory = _section(raw, "memory")
    scoring = _section(raw, "scoring")
    evaluation = _section(raw, "evaluation")
    output = _section(raw, "output")

    device = str(runtime.get("device", ""))
    if device not in ("cpu", "cuda", "auto"):
        raise ConfigError("runtime.device must be 'cpu', 'cuda', or 'auto'.")
    workers = _positive_int(runtime, "num_workers", minimum=0)
    if workers != 0:
        raise ConfigError("runtime.num_workers must be 0 on this CPU setup.")
    batch_size = _positive_int(runtime, "batch_size", minimum=1)
    if batch_size not in (1, 2):
        raise ConfigError("runtime.batch_size must be 1 or 2.")

    dataset_name = str(data.get("dataset", "mvtec"))
    if dataset_name not in ("mvtec", "visa"):
        raise ConfigError("data.dataset must be 'mvtec' or 'visa'.")
    categories = tuple(str(item) for item in _sequence(data, "categories"))
    if not categories:
        raise ConfigError("data.categories must list at least one category.")
    catalog = MVTEC_CATEGORIES if dataset_name == "mvtec" else VISA_CATEGORIES
    unknown = [item for item in categories if item not in catalog]
    if unknown:
        allowed = ", ".join(catalog)
        raise ConfigError(
            f"Unsupported categories {unknown} for dataset {dataset_name!r}. Allowed: {allowed}."
        )
    if len(set(categories)) != len(categories):
        raise ConfigError("data.categories contains duplicates.")

    data_root = _resolve_dir(root, data.get("root"), "data.root")
    if "mvtec_root" in data and data.get("mvtec_root") is not None:
        mvtec_root = _resolve_dir(root, data.get("mvtec_root"), "data.mvtec_root")
    elif dataset_name == "mvtec":
        mvtec_root = data_root
    else:
        mvtec_root = (root / "datasets" / "mvtec").resolve()
    if "visa_root" in data and data.get("visa_root") is not None:
        visa_root = _resolve_dir(root, data.get("visa_root"), "data.visa_root")
    elif dataset_name == "visa":
        visa_root = data_root
    else:
        visa_root = (root / "datasets" / "visa").resolve()
    visa_split_csv = str(data.get("visa_split_csv", "split_csv/1cls.csv")).strip()
    if not visa_split_csv:
        raise ConfigError("data.visa_split_csv must be a non-empty path.")

    image_size = _positive_int(data, "image_size", minimum=32)
    if image_size % 32 != 0:
        raise ConfigError("data.image_size must be a multiple of 32.")
    mean = _float_triple(data, "mean")
    std = _float_triple(data, "std")
    if any(value == 0 for value in std):
        raise ConfigError("data.std values must be non-zero.")

    backbone = str(model.get("backbone", ""))
    if backbone not in ("resnet18", "wide_resnet50_2"):
        raise ConfigError("model.backbone must be 'resnet18' or 'wide_resnet50_2'.")
    weights = str(model.get("weights", ""))
    if weights not in ("imagenet", "none"):
        raise ConfigError("model.weights must be 'imagenet' or 'none'.")
    layers = tuple(str(item) for item in _sequence(model, "layers"))
    if not layers or any(layer not in ("layer2", "layer3") for layer in layers):
        raise ConfigError("model.layers must be a non-empty subset of layer2 and layer3.")
    if len(set(layers)) != len(layers):
        raise ConfigError("model.layers contains duplicates.")
    neighborhood = _positive_int(model, "neighborhood", minimum=1)
    if neighborhood % 2 == 0:
        raise ConfigError("model.neighborhood must be a positive odd integer.")

    ratio = float(memory.get("coreset_ratio", 0))
    if not 0 < ratio <= 1:
        raise ConfigError("memory.coreset_ratio must be in the interval (0, 1].")

    return ProjectConfig(
        seed=_positive_int(raw, "seed", minimum=0),
        runtime=RuntimeConfig(device=device, num_workers=workers, batch_size=batch_size),
        data=DataConfig(
            root=data_root,
            categories=categories,
            image_size=image_size,
            mean=mean,
            std=std,
            dataset=dataset_name,
            mvtec_root=mvtec_root,
            visa_root=visa_root,
            visa_split_csv=visa_split_csv,
        ),
        model=ModelConfig(
            backbone=backbone,
            weights=weights,
            layers=layers,
            neighborhood=neighborhood,
        ),
        memory=MemoryConfig(
            coreset_ratio=ratio,
            max_bank_size=_positive_int(memory, "max_bank_size", minimum=1),
            preselect_max=_positive_int(memory, "preselect_max", minimum=1),
            patches_per_image=_positive_int(memory, "patches_per_image", minimum=1),
            query_chunk=_positive_int(memory, "query_chunk", minimum=1),
            bank_chunk=_positive_int(memory, "bank_chunk", minimum=1),
        ),
        scoring=ScoringConfig(
            score_neighbors=_positive_int(scoring, "score_neighbors", minimum=1),
            heatmap_smooth_sigma=_non_negative_float(scoring, "heatmap_smooth_sigma"),
        ),
        evaluation=EvaluationConfig(
            max_pixels=_positive_int(evaluation, "max_pixels", minimum=1000),
            save_examples=_positive_int(evaluation, "save_examples", minimum=0),
            image_threshold=_optional_non_negative(evaluation, "image_threshold"),
            pro_fpr_limit=_unit_interval(evaluation, "pro_fpr_limit", default=0.3),
            validation_ratio=_ratio(evaluation, "validation_ratio"),
            threshold_policy=_threshold_policy(evaluation),
            validation_percentile=_percentile(evaluation, "validation_percentile"),
        ),
        output=OutputConfig(
            directory=_resolve_dir(root, output.get("directory"), "output.directory")
        ),
    )


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid config section: {name}")
    return value


def _sequence(section: dict, name: str) -> list:
    value = section.get(name)
    if not isinstance(value, list):
        raise ConfigError(f"{name} must be a list.")
    return value


def _positive_int(section: dict, name: str, minimum: int) -> int:
    value = section.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}.")
    return value


def _ratio(section: dict, name: str) -> float:
    value = section.get(name, 0.0)
    if value is None:
        value = 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) < 1:
        raise ConfigError(f"{name} must be a number in the interval [0, 1).")
    return float(value)


def _percentile(section: dict, name: str) -> float:
    value = section.get(name, 100)
    if value is None:
        value = 100
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 100:
        raise ConfigError(f"{name} must be a number from 0 to 100.")
    return float(value)


def _threshold_policy(section: dict) -> str:
    value = str(section.get("threshold_policy", "validation_max"))
    if value not in ("validation_max", "oracle_f1_on_test"):
        raise ConfigError(
            "evaluation.threshold_policy must be 'validation_max' or 'oracle_f1_on_test'."
        )
    return value


def _unit_interval(section: dict, name: str, default: float) -> float:
    if name not in section or section[name] is None:
        value = default
    else:
        value = section[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) <= 1:
        raise ConfigError(f"{name} must be a number in the interval (0, 1].")
    return float(value)


def _optional_non_negative(section: dict, name: str) -> float | None:
    if name not in section or section[name] is None:
        return None
    return _non_negative_float(section, name)


def _non_negative_float(section: dict, name: str) -> float:
    value = section.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ConfigError(f"{name} must be a number >= 0.")
    return float(value)


def _float_triple(section: dict, name: str) -> tuple[float, float, float]:
    value = section.get(name)
    if not isinstance(value, list) or len(value) != 3:
        raise ConfigError(f"{name} must be a list of three numbers.")
    try:
        numbers = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must contain numbers.") from exc
    return numbers  # type: ignore[return-value]


def _resolve_dir(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a path string.")
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def config_to_dict(config: ProjectConfig) -> dict:
    """JSON-ready copy of the settings used for a run."""
    return {
        "seed": config.seed,
        "runtime": {
            "device": config.runtime.device,
            "num_workers": config.runtime.num_workers,
            "batch_size": config.runtime.batch_size,
        },
        "data": {
            "dataset": config.data.dataset,
            "root": str(config.data.root),
            "mvtec_root": None if config.data.mvtec_root is None else str(config.data.mvtec_root),
            "visa_root": None if config.data.visa_root is None else str(config.data.visa_root),
            "visa_split_csv": config.data.visa_split_csv,
            "categories": list(config.data.categories),
            "image_size": config.data.image_size,
            "mean": list(config.data.mean),
            "std": list(config.data.std),
        },
        "model": {
            "backbone": config.model.backbone,
            "weights": config.model.weights,
            "layers": list(config.model.layers),
            "neighborhood": config.model.neighborhood,
        },
        "memory": {
            "coreset_ratio": config.memory.coreset_ratio,
            "max_bank_size": config.memory.max_bank_size,
            "preselect_max": config.memory.preselect_max,
            "patches_per_image": config.memory.patches_per_image,
            "query_chunk": config.memory.query_chunk,
            "bank_chunk": config.memory.bank_chunk,
        },
        "scoring": {
            "score_neighbors": config.scoring.score_neighbors,
            "heatmap_smooth_sigma": config.scoring.heatmap_smooth_sigma,
        },
        "evaluation": {
            "max_pixels": config.evaluation.max_pixels,
            "save_examples": config.evaluation.save_examples,
            "image_threshold": config.evaluation.image_threshold,
            "pro_fpr_limit": config.evaluation.pro_fpr_limit,
            "validation_ratio": config.evaluation.validation_ratio,
            "threshold_policy": config.evaluation.threshold_policy,
            "validation_percentile": config.evaluation.validation_percentile,
        },
        "output": {"directory": str(config.output.directory)},
    }

