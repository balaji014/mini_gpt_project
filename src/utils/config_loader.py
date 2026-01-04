import yaml
from pathlib import Path

def load_yaml_config(config_path: str) -> dict:
    """
    Loads a YAML configuration file and returns it as a dictionary.
    """
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
