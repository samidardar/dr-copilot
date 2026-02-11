"""
Configuration utilities for loading and managing YAML configs.
"""

import os
import yaml
from typing import Dict, Any
from pathlib import Path


class Config:
    """Configuration class with dict-like access."""
    
    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict
        
    def __getitem__(self, key):
        return self._config[key]
    
    def __getattr__(self, key):
        try:
            return self._config[key]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{key}'")
    
    def get(self, key, default=None):
        return self._config.get(key, default)
    
    def __repr__(self):
        return f"Config({self._config})"
    
    def to_dict(self):
        return self._config


def load_config(config_path: str) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Config object
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Load default config if specified
    if 'base_config' in config_dict:
        base_path = config_dict['base_config']
        if not os.path.isabs(base_path):
            base_path = os.path.join(os.path.dirname(config_path), base_path)
        
        with open(base_path, 'r') as f:
            base_config = yaml.safe_load(f)
        
        # Merge configs (override base with current)
        config_dict = merge_configs(base_config, config_dict)
        del config_dict['base_config']
    
    return Config(config_dict)


def merge_configs(base: Dict, override: Dict) -> Dict:
    """
    Recursively merge two config dictionaries.
    Override values take precedence.
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    
    return result


def save_config(config: Config, save_path: str):
    """Save configuration to YAML file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False)
