"""
Configuration loader for VoiceBot system.
Loads and validates config from YAML and provides typed access.
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_config: Optional[Dict[str, Any]] = None
_CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load config from YAML file. Caches after first load."""
    global _config
    if _config is not None:
        return _config

    config_path = Path(path) if path else _CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        _config = yaml.safe_load(f)

    # Allow environment variable overrides
    _apply_env_overrides(_config)

    logger.info(f"Config loaded from {config_path}")
    return _config


def get_config(section: Optional[str] = None) -> Any:
    """Get config or a specific section."""
    cfg = load_config()
    if section:
        if section not in cfg:
            raise KeyError(f"Config section '{section}' not found")
        return cfg[section]
    return cfg


def _apply_env_overrides(config: Dict[str, Any]) -> None:
    """Allow ENV vars to override config. Pattern: VOICEBOT_ASR_DEVICE=cpu"""
    prefix = "VOICEBOT_"
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].lower().split("_", 1)
        if len(parts) == 2:
            section, param = parts
            if section in config and isinstance(config[section], dict):
                if param in config[section]:
                    # Cast to original type
                    original = config[section][param]
                    try:
                        if isinstance(original, bool):
                            config[section][param] = value.lower() in ("true", "1", "yes")
                        elif isinstance(original, int):
                            config[section][param] = int(value)
                        elif isinstance(original, float):
                            config[section][param] = float(value)
                        else:
                            config[section][param] = value
                        logger.info(f"ENV override applied: {section}.{param} = {value}")
                    except (ValueError, TypeError):
                        logger.warning(f"Could not cast ENV override {key}={value}")
