import os

import yaml


def _expand(x):
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    return os.path.expandvars(x) if isinstance(x, str) else x


def load_config(path, overrides=None):
    """YAML config with $ENV expansion and optional `inherit:` base file."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if base := cfg.pop("inherit", None):
        merged = load_config(os.path.join(os.path.dirname(path), base))
        _merge(merged, cfg)
        cfg = merged
    if overrides:
        _merge(cfg, overrides)
    return _expand(cfg)


def _merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v
