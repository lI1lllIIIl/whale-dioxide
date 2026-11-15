"""Offline configurations select base peers explicitly, never old run artifacts."""
import json
from pathlib import Path


def load_fresh_alternating(path, overrides=(), **kwargs):
    from training.alternating import load_config
    return load_config(path, ['roles.interrupt.checkpoint=null', *overrides], **kwargs)


def load_fresh_survival(path):
    from training.survival import validate_config
    value = json.loads(Path(path).read_text())
    for role in ('task', 'thinking', 'interrupt'):
        value[role+'_adapter'] = None
    return validate_config(value)
