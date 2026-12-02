"""VST3 编辑器与独立进程中的音频效果。"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

STAGES = {'declip': '削波修复', 'compression': '人声压缩', 'deess': '去齿'}


class EffectError(RuntimeError):
    pass


def state_path(folder, plugin_path):
    key = hashlib.sha256(os.path.normcase(plugin_path).encode('utf-8')).hexdigest()[:20]
    return folder/(key+'.state')


def state_revision(path):
    files = (path, path.with_suffix('.params.json'))
    return tuple(hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else '' for p in files)


def _load_state(plugin, state_path):
    if state_path.is_file():
        plugin.raw_state = state_path.read_bytes()
    parameters_path = state_path.with_suffix(".params.json")
    if parameters_path.is_file():
        saved = json.loads(parameters_path.read_text(encoding="utf-8"))
        parameters = plugin.parameters
        for name, value in saved.items():
            if name in parameters:
                parameter = parameters[name]
                parameter.raw_value = value
                if abs(parameter.raw_value-value) > .002:
                    raise RuntimeError(f"插件参数无法恢复：{name}")


def _save_state(plugin, state_path):
    state_path.parent.mkdir(parents=True, exist_ok=True)
    parameters = {name:float(parameter.raw_value) for name,parameter in plugin.parameters.items()
                  if parameter.is_automatable}
    temp = state_path.with_suffix(".tmp")
    temp.write_bytes(plugin.raw_state)
    temp.replace(state_path)
    parameters_path = state_path.with_suffix(".params.json")
    temp = state_path.with_suffix(".params.tmp")
    temp.write_text(json.dumps(parameters,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(parameters_path)


def _load_plugin(plugin_path):
    from pedalboard import load_plugin

    plugin_path = Path(plugin_path)
    if plugin_path.suffix.lower() != ".vst3" or not plugin_path.exists():
        raise ValueError("请选择存在的 VST3 插件文件或文件夹。")
    binary = plugin_path/'Contents'/'x86_64-win'/plugin_path.name
    if plugin_path.is_dir() and binary.is_file():
        plugin_path = binary
    return load_plugin(str(plugin_path))


def open_editor(plugin_path, state_path, close_event=None):
    state_path = Path(state_path)
    plugin = _load_plugin(plugin_path)
    _load_state(plugin,state_path)
    plugin.show_editor(close_event)
    _save_state(plugin,state_path)


def render_effect(samples, *, sr, path, state, revision):
    state = Path(state)
    if tuple(revision) != state_revision(state):
        raise RuntimeError('插件设置已变化，请重试')
    plugin = _load_plugin(path)
    if not plugin.is_effect or plugin.is_instrument:
        raise ValueError('请选择可处理音频的效果插件')
    _load_state(plugin, state)
    if tuple(revision) != state_revision(state):
        raise RuntimeError('插件设置已变化，请重试')

    # 人声链是单声道。对要求双声道输入的效果插件复制输入，返回时折回单声道。
    source = np.asarray(samples, dtype=np.float32)
    stereo_input = False
    try:
        result = plugin.process(source, sr)
    except ValueError:
        stereo_input = True
        result = plugin.process(np.stack((source, source)), sr)
    if result.ndim == 2 and result.shape[0] in (1, 2):
        result = np.mean(result, axis=0)
    missing = source.size - result.size
    latency = plugin.reported_latency_samples
    if 0 < missing <= latency:
        silence = np.zeros((2, max(3, latency)) if stereo_input else latency, dtype=np.float32)
        tail = plugin.process(silence, sr, reset=False)
        result = np.concatenate((result, tail.mean(axis=0) if tail.ndim == 2 else tail))[:source.size]
    if result.shape != source.shape or not np.isfinite(result).all():
        raise RuntimeError('插件返回了无效的人声音频')
    return result, {'name': plugin.name, 'latency_samples': latency}


def apply_effect(stage, samples, sr, effect, *, checkpoint=None):
    from .vst_worker import render_isolated

    label = effect_error_label(stage, effect)
    try:
        return render_isolated('--effect-worker', samples, checkpoint=checkpoint, timeout=180,
                               error_label=label, sr=sr, **effect)
    except InterruptedError:
        raise
    except RuntimeError as error:
        raise EffectError(str(error)) from error
    except OSError as error:
        raise EffectError(f'{label}：{error}') from error


def effect_error_label(stage, effect):
    return f'VST3 · {STAGES[stage]} · {Path(effect["path"]).stem} 处理失败'
