"""Shared desktop parameters, versioned export, and serial batch processing."""
import json
import re
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import soundfile as sf

from .config import VOC_SR
from .signalsmith import ENGINE

AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.aiff', '.wma'}
DESKTOP_RENDERER = ENGINE
DEFAULT_PARAMS = dict(correction=50, beauty=50, fusion=50, ratio=0, mixdown=100,
                      mix_effects=True, dry_has_backing=False, alignment_language='auto')
FINE_SCALES = dict(denoise_strength=100, mix_lowcut_hz=1, strength=100, register_detail=100,
                   rhythm_strength=100, rhythm_max_rate=100, max_shift_cents=1, large_note_limit_cents=1,
                   mix_eq=100, mix_harmonics=100, mix_compression=100, mix_deess=100,
                   mix_reverb=100, mix_delay=100, vocal_gain_db=1, mix_duck=100)


def _correction_curve(value):
    detail = max(0, 2 * value - 100)
    cleanup = min(100, 2 * value)
    return dict(strength=min(1.5 * value, 50 + .5 * value), rhythm_strength=cleanup,
                denoise_strength=cleanup, register_detail=detail, rhythm_max_rate=16 + .04 * detail)


def _beauty_curve(value):
    tone = min(100, 2 * value)
    return dict(mix_lowcut_hz=.75 * tone, mix_eq=2 * value, mix_compression=tone,
                mix_deess=tone, mix_harmonics=tone)


def _fusion_curve(value):
    return dict(mix_reverb=2 * value, mix_delay=min(100, 2 * value), mix_duck=min(140, 2 * value))


MACRO_CURVES = dict(correction=_correction_curve, beauty=_beauty_curve, fusion=_fusion_curve,
                    ratio=lambda value: dict(vocal_gain_db=.06 * value))
MACRO_STEPS = {axis: {value: curve(value) for value in range(-100 if axis == 'ratio' else 0, 101)}
               for axis, curve in MACRO_CURVES.items()}


def options_from(p):
    """感知参数映射，兼容旧预设的修正、音色、空间与人声增益。"""
    from .mastering import TARGET_LUFS, TRUE_PEAK_CEILING
    from .pipeline import Options
    from .presets import genre_options

    from .mixing import normalize_vocal_eq
    language = p.get('alignment_language', DEFAULT_PARAMS['alignment_language'])
    vocal_eq = normalize_vocal_eq(p.get('vocal_eq'))
    if genre := (p.get('genre_preset') or ''):
        return replace(genre_options(genre, dry_has_backing=bool(p.get('dry_has_backing'))),
                       alignment_language=language, vocal_eq=vocal_eq)
    detail, rate, harmonics, density = 0., .16, 1., 1.
    mute_gaps = False
    if 'correction' in p:
        fine_defaults = {key: value for axis, curve in MACRO_CURVES.items() for key, value in curve(p[axis]).items()}
        if not any(k in p for k in ('strength','rhythm_strength','rhythm','denoise_strength','denoise','declip')):
            detail = fine_defaults['register_detail'] / 100
            rate = fine_defaults['rhythm_max_rate'] / 100
        if not any(k in p for k in ('mix_lowcut_hz','mix_eq','mix_compression','mix_deess')):
            harmonics = fine_defaults['mix_harmonics'] / 100
        density = p['mixdown'] / 100
        enabled = p['correction'] > 0
        p = {'rhythm': enabled, 'denoise': enabled, 'declip': enabled, **fine_defaults, **p}
        mute_gaps = bool(p['strength'] or (p['rhythm'] and p['rhythm_strength'])
                         or (p['denoise'] and p['denoise_strength']) or p['declip'])
    options = Options(strength=p['strength']/100, pitch_mode='register', max_shift_cents=450, register_detail=detail,
        octave='auto', rhythm=bool(p['rhythm']), rhythm_strength=p['rhythm_strength']/100,
        mix=True, mix_effects=bool(p['mix_effects']), comparison=True, renderer=DESKTOP_RENDERER,
        rhythm_mode='full', rhythm_max_rate=rate, denoise=bool(p['denoise']), denoise_strength=p['denoise_strength']/100,
        declip=bool(p['declip']), vocal_gain_db=float(p['vocal_gain_db']), mix_space=1.,
        mix_lowcut_hz=float(p['mix_lowcut_hz']), mix_eq=p['mix_eq']/100,
        mix_compression=p['mix_compression']/100, mix_deess=p['mix_deess']/100, mix_harmonics=harmonics,
        mix_reverb=p['mix_reverb']/100, mix_delay=p['mix_delay']/100, mix_duck=p['mix_duck']/100,
        fixed_master=True, target_lufs=TARGET_LUFS, true_peak_ceiling=TRUE_PEAK_CEILING, master_density=density,
        dry_has_backing=bool(p.get('dry_has_backing')), mute_reference_gaps=mute_gaps, alignment_language=language,
        vocal_eq=vocal_eq,
        mix_profile={'adaptive_eq': True, 'ms_duck': True, 'perceptual_balance': True})
    fine = p.get('fine_tuning', {})
    if not fine:
        return options
    overrides = {key: float(fine[key]) / scale for key, scale in FINE_SCALES.items() if key in fine}
    for amount, flag in (('rhythm_strength', 'rhythm'), ('denoise_strength', 'denoise')):
        if amount in overrides:
            overrides[flag] = overrides[amount] > 0
    options = replace(options, **overrides)
    if 'correction' in p:
        options.mute_reference_gaps = bool(options.strength or options.declip or
            (options.rhythm and options.rhythm_strength) or (options.denoise and options.denoise_strength))
    return options


def sound_parameters(params):
    """Return the active manual settings in the units used by the fine controls."""
    from .register import LARGE_NOTE_LIMIT_CENTS

    options = options_from(params)
    values = {key: getattr(options, key) for key in FINE_SCALES}
    for amount, enabled in (('rhythm_strength', options.rhythm), ('denoise_strength', options.denoise)):
        if not enabled:
            values[amount] = 0.
    if values['large_note_limit_cents'] is None:
        values['large_note_limit_cents'] = LARGE_NOTE_LIMIT_CENTS
    return {key: value * FINE_SCALES[key] for key, value in values.items()}


def sound_control_values(params):
    """Read the same effective settings in the fine and linked views without changing the mix."""
    fine = sound_parameters(params)
    edited = params.get('fine_tuning', {}).keys() | params.keys()
    basic = {}
    for axis, steps in MACRO_STEPS.items():
        lower, upper = next(iter(steps.values())), steps[100]
        targets = [(key, fine[key], upper[key] - lower[key]) for key in lower if key in edited]
        if targets:
            def distance(value):
                error = sum(((steps[value][key] - actual) / span)**2 for key, actual, span in targets)
                return round(error, 12), abs(value - params[axis])

            basic[axis] = min(steps, key=distance)
    return {'fine': fine, 'basic': basic}


def next_version(folder, stem):
    pattern = re.compile(re.escape(stem) + r'_V(\d+)(?:_(?:reference_vocal|instrumental|processed_vocal))?\.wav$', re.I)
    taken = [int(m.group(1)) for f in Path(folder).glob('*.wav') if (m := pattern.match(f.name))]
    return max(taken, default=0)+1


def export_job(dry, song, output, options, session, *, work=None, log=print, audition=False,
               reference_vocal=None, instrumental=None, save_original_stems=False, save_processed_vocal=False,
               lyrics_path=None, checkpoint=None):
    from .pipeline import run
    from .reporting import build, html_report

    capture = {}
    temp = Path(tempfile.mkdtemp(dir=session))/'成品.wav'
    report = run(dry, song, str(temp), work_dir=work, opts=options, log=log, capture=capture,
                 reference_vocal=reference_vocal, instrumental=instrumental, capture_vocal_mix=save_processed_vocal,
                 lyrics_path=lyrics_path, checkpoint=checkpoint)
    stems = {}
    if save_original_stems:
        stems.update(reference_vocal=capture['reference_original'], instrumental=capture['inst_original'])
    if save_processed_vocal:
        stems['processed_vocal'] = capture.pop('vocal_mix')
    result = {'report': report}
    if audition:
        from .preview import prepare
        log('[试听] 准备前后对照')
        tracks, sr, stats = prepare(report['comparison_before'], report['output'])
        result.update(tracks=tracks, sr=sr, preview=stats, capture=capture)
    log('[报告] 测量成品')
    metrics = build(report, report['comparison_before'], report['output'], capture=capture)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stem = Path(dry).stem
    while True:
        n = next_version(output, stem)
        target = output/f'{stem}_V{n}.wav'
        try:
            stream = target.open('xb')
            break
        except FileExistsError:
            continue
    json_path, html_path = (target.with_suffix(suffix) for suffix in ('.report.json', '.report.html'))
    stem_paths = {key: output/f'{target.stem}_{key}.wav' for key in stems}
    created = [target]
    try:
        with stream, temp.open('rb') as source:
            shutil.copyfileobj(source, stream)
        for key, path in stem_paths.items():
            with path.open('xb') as handle:
                created.append(path)
                sf.write(handle, stems[key].T, VOC_SR, format='WAV', subtype='FLOAT')
        if stem_paths:
            report['stems'] = {key: str(path) for key, path in stem_paths.items()}
        saved = dict(report, output=str(target), audio_analysis=metrics)
        saved.pop('vocal_stem', None)
        saved.pop('comparison_before', None)
        created.append(json_path)
        json_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding='utf-8')
        created.append(html_path)
        html_path.write_text(html_report(saved, metrics, target), encoding='utf-8')
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return dict(result, analysis=metrics, version=n, path=str(target), html=str(html_path))


def run_batch(items, output, params, *, work=None, log=print, update=lambda _: None, cancelled=lambda: False):
    """Each item owns its reference and dry-cleanup flag. Failures are isolated."""
    results = []

    def checkpoint(message):
        if cancelled():
            raise InterruptedError('已停止批处理')
        log(message)

    for index, item in enumerate(items):
        if cancelled():
            break
        status = dict(index=index, state='running')
        update(status)
        try:
            dry = Path(item['dry'])
            reference = {key: Path(item[key]) for key in ('song', 'reference_vocal', 'instrumental') if item.get(key)}
            for path in (dry, *reference.values()):
                if not path.is_file() or path.suffix.lower() not in AUDIO_EXTS:
                    raise ValueError(f'音频文件不可用：{path}')
            overrides = {key: item[key] for key in ('dry_has_backing', 'alignment_language') if key in item}
            options = options_from({**params, **overrides})
            if params.get('vst_effects'):
                options = replace(options, vst_effects=params['vst_effects'])
            with tempfile.TemporaryDirectory(prefix='shadowvox-batch-') as session:
                result = export_job(dry, reference.pop('song', None), output, options, session, work=work,
                                    log=checkpoint, **reference,
                                    save_original_stems=bool(params.get('save_original_stems')),
                                    save_processed_vocal=bool(params.get('save_processed_vocal')),
                                    lyrics_path=item.get('lyrics_path', params.get('lyrics_path')))
            status = dict(index=index, state='done', output=result['path'], html=result['html'])
        except InterruptedError:
            status = dict(index=index, state='cancelled')
        except Exception as exc:
            status = dict(index=index, state='error', error=str(exc))
        results.append(status)
        update(status)
        if status['state'] == 'cancelled':
            break
    return results
