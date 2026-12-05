"""Offline configuration validation; no HTTP dependency or game connection required."""
import json
from pathlib import Path
import subprocess
from .assistance import assisted
from .game import ROOT
from .game_tools import TOOLS
from .poi import TOOLS as POI_TOOLS
from .game_skills import GAME_SKILL_TOOLS
from .hybrid_skills import HYBRID_TOOLS
from .runner import Mode
from .interrupts import settings
from .local_map import settings as map_settings
from .model_coordinates import coordinate_prompt
from .model import validate_model_options


def exact(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError('Invalid fields in ' + name)


def integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('Invalid ' + name)


def text(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 1000:
        raise ValueError('Invalid ' + name)


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    exact(config, 'schema_version environment initial_mode max_turns history_turns max_context_chars modes'
          + (' distilled_hybrid' if 'distilled_hybrid' in config else '')
          + (' controller_assistance' if 'controller_assistance' in config else '')
          + (' interrupts' if 'interrupts' in config else '')
          + (' local_map' if 'local_map' in config else ''), 'harness')
    config['controller_assistance'] = assisted(config)
    config['local_map'] = map_settings(config.get('local_map'))
    if 'interrupts' in config:
        if config['interrupts'] is None: raise ValueError('interrupts must be an object')
        config['interrupts'] = settings(config['interrupts'])
    if type(config['schema_version']) is not int or config['schema_version'] != 1:
        raise ValueError('Expected harness schema v1')
    Mode(config['initial_mode'])
    integer(config['max_turns'], 1, 50000, 'max_turns')
    integer(config['history_turns'], 1, 50, 'history_turns')
    if config['max_context_chars'] is not None:
        integer(config['max_context_chars'], 1, 1000000, 'max_context_chars')
    text(config['environment'], 'environment')
    environment_path = (path.parent/config['environment']).resolve()
    subprocess.run(['node', str(ROOT/'src/cli.ts'), 'validate', '--config', str(environment_path)],
                   cwd=ROOT, capture_output=True, text=True, check=True)
    environment = json.loads(environment_path.read_text())
    tools = [*TOOLS, *HYBRID_TOOLS, *GAME_SKILL_TOOLS, *POI_TOOLS]
    names = {tool['name'] for tool in tools}
    exact(config['modes'], 'task thinking interrupt', 'modes')
    prompts = {}
    for mode in Mode:
        entry = config['modes'][mode.value]
        fields = 'model prompt_file tools observe'
        if 'history_turns' in entry:
            fields += ' history_turns'
            integer(entry['history_turns'], 1, 50, 'mode history_turns')
        exact(entry, fields, mode.value)
        validate_model_options(entry['model'])
        for name in ['endpoint_env', 'model_env', 'api_key_env', 'api_key_file']:
            if name in entry['model']:
                text(entry['model'][name], name)
        integer(entry['model']['timeout_ms'], 100, 300000, 'model timeout')
        completion_limit = 16384 if entry['model'].get('provider') == 'deepseek' else 8192
        integer(entry['model']['max_completion_tokens'], 64, completion_limit, 'completion budget')
        if entry['observe'] is not True:
            raise ValueError('World-coordinate decisions require automatic observations')
        selected = entry['tools']
        if not isinstance(selected, list) or any(not isinstance(name, str) or name not in names for name in selected) or len(set(selected)) != len(selected):
            raise ValueError('Invalid or duplicate game tool in mode ' + mode.value)
        text(entry['prompt_file'], 'prompt_file')
        prompts[mode] = (path.parent/entry['prompt_file']).read_text().strip()
        if not prompts[mode]:
            raise ValueError('Empty mode prompt')
        prompts[mode] = coordinate_prompt(prompts[mode], mode.value)
    if config.get('interrupts', {}).get('enabled') and not config['modes']['interrupt']['observe']:
        raise ValueError('Event interrupts require automatic interrupt observations')
    return config, environment_path, environment, prompts, tools
