"""Agent controls shared by the single and batch desktop render commands."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile

FINE = {
    'denoise_strength': (0, 100), 'mix_lowcut_hz': (0, 180), 'strength': (0, 100),
    'register_detail': (0, 100), 'rhythm_strength': (0, 100), 'rhythm_max_rate': (1, 30),
    'max_shift_cents': (50, 450), 'large_note_limit_cents': (100, 600),
    'mix_eq': (0, 200), 'mix_harmonics': (0, 150), 'mix_compression': (0, 150),
    'mix_deess': (0, 150), 'mix_reverb': (0, 200), 'mix_delay': (0, 150),
    'vocal_gain_db': (-12, 12), 'mix_duck': (0, 140),
}
EQ = dict.fromkeys(('low', 'low_mid', 'mid', 'presence', 'air'), (-6, 6))


def assignments(values, limits):
    result = {}
    for argument in values:
        key, _, raw = argument.partition('=')
        if key not in limits:
            raise ValueError('Unknown control: ' + key)
        value = float(raw)
        lo, hi = limits[key]
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{key} requires {lo}..{hi}')
        result[key] = value
    return result


def apply_slot(slot, params, args):
    """Resolve the workbench snapshot; explicit CLI controls win."""
    from .preset_slots import slots
    snap = slots('get', slot)
    legacy = snap.get('legacy', {**snap['params'], **snap.get('switches', {})})
    macro_groups = {
        'correction': ('strength','rhythm_strength','denoise_strength','rhythm','denoise','declip'),
        'beauty': ('mix_lowcut_hz','mix_eq','mix_compression','mix_deess'),
        'fusion': ('mix_duck','mix_reverb','mix_delay'), 'ratio': ('vocal_gain_db',), 'mixdown': (),
    }
    flags = {arg.partition('=')[0] for arg in args}
    for key, old_keys in macro_groups.items():
        if '--' + key in flags:
            continue
        value = snap['params'].get(key, params[key])
        lower = -100 if key == 'ratio' else 0
        if type(value) not in (float,int) or not lower <= value <= 100:
            raise ValueError('Invalid preset control: ' + key)
        params[key] = value
        params.update({k:legacy[k] for k in old_keys if k in legacy})
    for k in ('rhythm','denoise','declip'):
        if k in params and type(params[k]) is not bool:
            raise ValueError('Invalid preset switch: ' + k)
    fine = assignments([f'{k}={v}' for k,v in snap.get('fineTuning',{}).items()],FINE)
    eq = assignments([f'{k}={v}' for k,v in snap.get('vocalEq',{}).items()],EQ)
    params['fine_tuning'] = {**fine, **params['fine_tuning']}
    params['vocal_eq'] = {**eq, **params['vocal_eq']}


def audition(argv):
    parser = argparse.ArgumentParser(prog='shadowvox audition', description='Render the workbench comparison signal to a new floating-point WAV.')
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--track', choices=('before', 'after', 'delta'), default='after')
    parser.add_argument('--equal-loudness', action='store_true')
    args = parser.parse_args(argv)
    import soundfile as sf
    from .preview import prepare
    try:
        tracks, sr, stats = prepare(args.before, args.after)
        gains = [10 ** (db / 20) for db in stats['gains_db']] if args.equal_loudness else [1., 1.]
        before, after = (track * gain for track, gain in zip(tracks, gains))
        signal = before if args.track == 'before' else after
        if args.track == 'delta':
            signal = after - before
        with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            sf.write(tmp, signal, sr, format='WAV', subtype='FLOAT')
            os.link(tmp, args.output)
        finally:
            tmp.unlink(missing_ok=True)
        print(json.dumps(dict(ok=True, output=str(args.output), sampleRate=sr, frames=len(signal), **stats)))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        return 1


def plugin_catalog():
    from .config import DATA_ROOT
    directory = DATA_ROOT / 'settings' / 'vst3'
    def load(name, default):
        path = directory / name
        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default
    routes = load('assignments.json', {})
    return directory, load('plugins.json', []), {
        k: {'path': v, 'enabled': True} if isinstance(v, str) else v for k, v in routes.items()}


def plugin_routes(values, use_profile):
    from .vst_host import STAGES, state_path, state_revision
    root, _, assignments = plugin_catalog() if use_profile or values else (None, [], {})
    selected = {k: v['path'] for k, v in assignments.items() if v.get('enabled')}
    for arg in values:
        stage, sep, pathname = arg.partition('=')
        if stage not in STAGES or not sep or not pathname:
            raise ValueError('Expected STAGE=PLUGIN.vst3')
        selected[stage] = pathname
    effects = {}
    for stage, pathname in selected.items():
        path = Path(pathname).resolve()
        if stage not in STAGES or path.suffix.lower() != '.vst3' or not path.exists():
            raise ValueError('Unknown VST3 stage or missing plugin')
        state = state_path(root, str(path))
        effects[stage] = dict(path=str(path), state=str(state), revision=state_revision(state))
    return effects


def vst_cli(argv):
    import subprocess
    import sys
    from .config import ROOT
    from .vst_host import state_path
    parser = argparse.ArgumentParser(prog='shadowvox vst', description='Inspect workbench plugin assignments or edit native VST3 settings.')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='List registered plugins and enabled routes')
    sub.add_parser('editor', help='Open a registered native plugin editor and wait for it to close').add_argument('plugin', type=Path)
    args = parser.parse_args(argv)
    try:
        root, plugins, routes = plugin_catalog()
        if args.command == 'list':
            print(json.dumps(dict(ok=True, plugins=plugins, routes=routes), ensure_ascii=False))
            return 0
        target = args.plugin.resolve()
        if target not in [Path(p).resolve() for p in plugins] or not target.exists():
            parser.error('Expected a registered plugin path from vst list')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            error = Path(tmp) / 'error.txt'
            prefix = [] if getattr(sys, 'frozen', False) else [str(ROOT / 'desktop.py')]
            code = subprocess.run([sys.executable, *prefix, '--plugin-editor', str(target), str(state_path(root,str(target))), str(error)],
                                  env={**os.environ, 'PYINSTALLER_RESET_ENVIRONMENT':'1'}).returncode
            if code:
                raise RuntimeError(error.read_text(encoding='utf-8') if error.is_file() else 'Plugin editor failed')
            print(json.dumps(dict(ok=True, plugin=str(target))))
            return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        return 1
