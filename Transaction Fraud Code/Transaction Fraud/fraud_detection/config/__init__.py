from pathlib import Path
import yaml

CONFIG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CONFIG_DIR.parent.parent
DEFAULT_CONFIG_PATH = CONFIG_DIR / "feature_config.yaml"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def load_config(config_path: Path | str | None = None) -> dict:
    """Load configuration from a YAML file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if "data" in config:
        for k, v in config["data"].items():
            p = Path(v)
            if not p.is_absolute() or str(p).startswith("D:"):
                if str(p).startswith("D:"):
                    rel = Path(*p.parts[2:])  # strip 'D:\\', 'Data Engineering', 'Transaction Fraud'
                    config["data"][k] = str(PROJECT_ROOT / rel)
                else:
                    config["data"][k] = str(PROJECT_ROOT / p)
    return config
