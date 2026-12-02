"""成品报告：从实际音频测量，供桌面界面与离线 HTML 共用。"""
from html import escape
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio, report_analysis
from .config import ALIGNMENT_LANGUAGES


CENTERS = (40, 63, 100, 160, 250, 400, 630, 1000, 1600, 2500, 4000, 6300, 10000, 16000)


def measure(path):
    """FFmpeg 对文件本身测量综合响度、响度范围与真峰值。"""
    info = sf.info(path)
    proc = subprocess.run([audio._ffmpeg_exe(), '-v', 'info', '-nostats', '-i', str(path),
        '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json', '-f', 'null', '-'],
        capture_output=True, check=True, **audio.subprocess_options())
    log = proc.stderr.decode(errors='replace')
    stats = json.loads(log[log.rfind('{'):log.rfind('}') + 1])

    def finite(key):
        value = float(stats[key])
        return round(value, 2) if math.isfinite(value) else None

    return dict(seconds=round(info.duration, 2), sample_rate=info.samplerate,
                channels=info.channels, lufs=finite('input_i'),
                true_peak_dbtp=finite('input_tp'), lra_lu=finite('input_lra'))


def spectrum(path):
    """整曲分块平均频谱，前后同一计算口径；不是效果器传递函数。"""
    size, hop = 4096, 2048
    window = np.hanning(size)
    power = np.zeros(size // 2 + 1, dtype=np.float64)
    count = 0
    with sf.SoundFile(path) as stream:
        sample_rate = stream.samplerate
        tail = np.empty((0, stream.channels), dtype=np.float32)
        while True:
            chunk = stream.read(65536, dtype='float32', always_2d=True)
            if not len(chunk):
                break
            samples = np.concatenate((tail, chunk), axis=0)
            if len(samples) < size:
                tail = samples
                continue
            frames = np.lib.stride_tricks.sliding_window_view(samples, size, axis=0)[::hop]
            transformed = np.fft.rfft(frames * window, axis=2)
            power += np.sum(np.mean(np.abs(transformed) ** 2, axis=1), axis=0)
            count += len(frames)
            tail = samples[len(frames) * hop:]
    if not count:
        return [None] * len(CENTERS)
    power /= count * np.sum(window) ** 2
    frequencies = np.fft.rfftfreq(size, 1 / sample_rate)
    values = []
    for hz in CENTERS:
        mask = (frequencies >= hz / 2**(1/6)) & (frequencies < hz * 2**(1/6))
        if not mask.any():
            mask[np.argmin(abs(frequencies - hz))] = True
        energy = float(np.sum(power[mask]))
        values.append(round(10 * math.log10(max(energy, 1e-14)), 1))
    return values


def build(report, before_path, output_path, capture=None):
    metrics = dict(before=measure(before_path), output=measure(output_path),
                spectrum=dict(centers=list(CENTERS), before=spectrum(before_path),
                              output=spectrum(output_path)),
                source_note='处理前为原始干声与同一分离伴奏的混合，已补偿整体位置；不是原唱成品。')
    options = report.get('options', {})
    source = report.get('song') or report.get('reference_vocal') or output_path
    metrics['visual'] = dict(schema=1, title=Path(source).stem,
        **report_analysis.results(report, capture),
        mix=dict(before=report_analysis.stereo_scope(before_path), after=report_analysis.stereo_scope(output_path)),
        processing=dict(pitch=options.get('strength', 0) > 0,
                        rhythm=bool(options.get('rhythm') and options.get('rhythm_strength', 1)),
                        mix=bool(options.get('mix_effects'))),
        targets=dict(lufs=options.get('target_lufs'), peak=options.get('true_peak_ceiling')))
    return metrics


def visual_payload(report, metrics, version, output_path):
    """应用和离线报告共用同一模型，不附带歌曲装饰贴图。"""
    return dict(version=version, name=Path(output_path).name, path=str(output_path),
        before=metrics['before'], output=metrics['output'], spectrum=metrics['spectrum'],
        visual={key: value for key, value in metrics.get('visual', {}).items() if key != 'art'},
        summary=summary_rows(report, metrics), parameters=parameter_rows(report),
        note=metrics['source_note'])


def _value(value, unit='', digits=1):
    if value is None:
        return '未测得'
    return f'{value:.{digits}f}{unit}'


def alignment_summary(rhythm):
    language = ALIGNMENT_LANGUAGES[rhythm['language']]
    basis = rhythm.get('alignment_basis')
    if basis == 'chinese-phonemes':
        return f'{language} · HubertFA 音素对齐'
    if basis == 'lyrics+audio':
        return f"{language} · Whisper 与声学匹配（{rhythm['lyric_anchors']} 个锚点）"
    if basis == 'audio':
        return f'{language} · 声学对齐'
    reason = '唱词识别不可用' if rhythm.get('lyric_error') else '唱词证据不足'
    return f'{language} · {reason}，保留原位置'


def summary_rows(report, metrics):
    options = report.get('options', {})
    rhythm = report.get('rhythm', {})
    align = report.get('align', {})
    denoise = report.get('denoise', {})
    declip = report.get('declip', {})
    if not options.get('rhythm') or not options.get('rhythm_strength', 1.):
        rhythm_text = '关闭局部节奏匹配'
    elif rhythm:
        rhythm_text = f"保护 {_value(rhythm.get('protected_seconds'), ' 秒')}；延长 {_value(rhythm.get('extra_duration_seconds', 0), ' 秒')}"
        scale = rhythm.get('global_tempo_scale')
        if scale is not None and abs(float(scale) - 1.0) >= 5e-4:
            rhythm_text += f"；速度适配 {(float(scale) - 1.0) * 100:+.2f}%"
    else:
        rhythm_text = '未得到节奏统计'
    rows = [
        ('程序版本', report.get('app_version', '旧报告未记录')),
        *( [('曲风预设', f"{options['genre_preset']}（独立配方）")] if options.get('genre_preset') else [] ),
        ('修音力度', f"{options.get('strength', 0) * 100:.0f}%"),
        ('平均音高修正量', _value(align.get('mean_abs_shift_cents'), ' 音分')),
        ('参考匹配置信度', _value(align.get('mean_confidence'), '', 2)),
        ('节奏匹配', rhythm_text),
        ('AI 降噪', f"开启 · {denoise.get('strength', 1) * 100:.0f}%" if denoise.get('enabled') else '关闭'),
        ('削波修复', f"VST3 · {declip['vst3']['name']}" if declip.get('vst3') else
         ('已应用' if declip.get('applied') else ('关闭' if declip.get('disabled') else '未检测到明显削波'))),
        ('处理时间', _value(report.get('elapsed_seconds'), ' 秒')),
    ]
    if (ks := report.get('key_shift')) and ks.get('applied'):
        rows.append(('自动调性适配', f"伴奏与参考自动移调 {ks['semitones']:+d} 半音（偏差 {ks['before_error_cents']:.0f} → {ks['after_error_cents']:.0f} 音分）"))
    if (pf := report.get('partial_fadeout')) and pf.get('applied'):
        rows.append(('半曲末尾淡出', f"唱至 {pf['last_vocal_seconds']:.1f}s，缓冲 {pf['buffer_seconds']:.1f}s 后淡出至 {pf['end_seconds']:.1f}s（原曲 {pf['original_song_seconds']:.1f}s）"))
    mixing_info = report.get('mixing') or {}
    for stage, label in (('compression', '人声压缩'), ('deess', '去齿')):
        if plugin := mixing_info.get('vst3', {}).get(stage):
            rows.append((label, f"VST3 · {plugin['name']}"))
    if (adp := mixing_info.get('adaptive_eq')) and adp.get('adaptive_bells'):
        bells_txt = ' · '.join(f"{hz:.0f}Hz {g:+.1f}dB" for hz, g, *_ in adp['adaptive_bells'])
        rows.append(('自适应声谱校正', bells_txt))
    if (msd := mixing_info.get('ms_duck')) and msd.get('enabled'):
        rows.append(('M/S 伴奏避让',
                     f"Mid 清晰 {msd['mid_pres_duck_db']:.1f} dB / 声体 {msd['mid_body_duck_db']:.1f} dB"
                     f"（{msd['body_band_hz'][0]:.0f}–{msd['body_band_hz'][1]:.0f} Hz）"))
    if rhythm.get('language') in ALIGNMENT_LANGUAGES:
        rows.append(('歌声对齐', alignment_summary(rhythm)))
    if lyrics := report.get('lyrics'):
        rows.append(('LRC 歌词', lyrics['detail']))
    separation = report.get('dry_separation')
    if separation:
        status = '复用缓存' if separation.get('cache_hit') else '已分离'
        rows.append(('干声伴奏分离', status if separation.get('enabled') else '关闭'))
    gap = report.get('reference_gap_mute')
    if gap:
        duration = _value(gap.get('muted_seconds'), ' 秒')
        rows.append(('原唱空档静音', duration if gap.get('enabled') else '关闭'))
        if gap.get('enabled') and 'retained_outside_reference_seconds' in gap:
            rows.append(('静音保护额外保留', _value(gap['retained_outside_reference_seconds'], ' 秒')))
    visual = metrics.get('visual', {})
    pitch, timing = visual.get('pitch', {}), visual.get('timing', {})
    measured = []
    if pitch.get('available'):
        measured += [('实测音高偏差中位数', f"{pitch['before_median']:.1f} → {pitch['after_median']:.1f} 音分"),
                     ('共同有效音高帧', str(pitch['common_frames']))]
    coverage = pitch.get('coverage')
    if coverage:
        measured.append(('原有有声帧的输出 F0 缺测', str(coverage['output_f0_missing_frames'])))
        if 'output_near_silent_input_voiced_frames' in coverage:
            measured.append(('原有有声帧的输出近静音', str(coverage['output_near_silent_input_voiced_frames'])))
    register = align.get('register_coverage')
    if register:
        if 'large_note_protected_notes' in register:
            measured.append(('大音差保护', f"{register['large_note_protected_notes']} 个音符 · "
                             f"{register['large_note_protected_frames']} 帧保留原音高"))
        else:
            measured.append(('大偏差帧已纳入修正规划',
                             f"{register['large_error_planned_frames']} / {register['large_error_frames']}"))
        measured.append(('音高规划跳过帧', f"无对应 {register['unmatched_reference_frames']} · "
                         f"参考无声 {register['reference_unvoiced_frames']} · 短段 {register['short_frames']} · "
                         f"不稳定 {register['unstable_frames']} · 音区冲突 {register['register_conflict_frames']}"))
    if timing.get('available'):
        measured += [('实测入点偏差中位数', f"{timing['before_median_ms']:.0f} → {timing['after_median_ms']:.0f} ms"),
                     ('共同原唱入点', str(timing['paired_onsets']))]
    if 'reference_onsets' in timing:
        measured.append(('未匹配原唱入点（前 → 后）',
                         f"{timing['before_unmatched_reference']} → {timing['after_unmatched_reference']} "
                         f"（共 {timing['reference_onsets']} 个）"))
    first = timing.get('first_reference_onset')
    if first:
        def onset_text(value):
            return '未匹配' if value is None else f'{value:+.0f} ms'
        measured.append(('首个原唱浊音入点（实测）', f"{onset_text(first['before_ms'])} → {onset_text(first['after_ms'])}"))
    phrase = rhythm.get('first_phrase')
    if phrase:
        before_ms, after_ms = phrase.get('residual_before_ms'), phrase.get('residual_after_ms')
        value = '首句对应不足' if before_ms is None or after_ms is None else f'{before_ms:+.0f} → {after_ms:+.0f} ms'
        if phrase.get('onset_basis') == 'activity_supported_by_lyrics':
            value += ' · 歌词与活动边界'
        measured.append(('首句进点残差（规划）', value))
    rows = measured+rows
    intervals = rhythm.get('unmatched_intervals_seconds', rhythm.get('protected_intervals_seconds', []))
    if coverage:
        intervals = [*intervals, *coverage.get('output_near_silent_intervals_seconds', ())]
    if intervals:
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1] + .05:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        def clock(seconds):
            minutes, tenths = divmod(max(0, round(seconds * 10)), 600)
            return f'{minutes:02d}:{tenths/10:04.1f}'
        positions = '、'.join(f'{clock(start)}–{clock(end)}' for start, end in merged[:6])
        if len(merged) > 6:
            positions += f' 等 {len(merged)} 段'
        rows.insert(4, ('建议试听位置', positions))
    return rows


def metric_rows(metrics):
    before, out = metrics['before'], metrics['output']
    return [
        ('综合响度', _value(before.get('lufs'), ' LUFS'), _value(out.get('lufs'), ' LUFS')),
        ('真峰值', _value(before.get('true_peak_dbtp'), ' dBTP'), _value(out.get('true_peak_dbtp'), ' dBTP')),
        ('响度范围', _value(before.get('lra_lu'), ' LU'), _value(out.get('lra_lu'), ' LU')),
        ('时长', _value(before.get('seconds'), ' 秒'), _value(out.get('seconds'), ' 秒')),
    ]


PARAM_LABELS = {
    'rhythm_strength': ('节奏强度', '%', 100), 'denoise_strength': ('降噪强度', '%', 100),
    'vocal_gain_db': ('人声音量', ' dB', 1), 'mix_lowcut_hz': ('低切', ' Hz', 1),
    'mix_eq': ('均衡', '%', 100), 'mix_compression': ('压缩', '%', 100),
    'mix_deess': ('去齿', '%', 100), 'mix_reverb': ('混响', '%', 100),
    'mix_delay': ('延时', '%', 100), 'mix_duck': ('伴奏避让', '%', 100),
    'target_lufs': ('目标响度', ' LUFS', 1), 'true_peak_ceiling': ('真峰值上限', ' dBTP', 1),
    'master_density': ('母带密度', '%', 100),
}


def parameter_rows(report):
    from .mixing import VOCAL_EQ_BANDS, normalize_vocal_eq

    options = report.get('options', {})
    rows = []
    for key, (label, unit, scale) in PARAM_LABELS.items():
        if options.get(key) is not None:
            rows.append((label, _value(options[key] * scale, unit)))
    eq = normalize_vocal_eq(options.get('vocal_eq'))
    if eq:
        parts = [f'{label} {eq[key]:+.1f} dB' for key, label, *_ in VOCAL_EQ_BANDS if abs(eq[key]) >= 0.05]
        if parts:
            rows.append(('人声 EQ', ' / '.join(parts)))
    rows.append(('混音效果', '开启' if options.get('mix_effects') else '关闭'))
    return rows


def svg_spectrum(data):
    centers = data['centers']
    values = [x for name in ('before', 'output') for x in data[name] if x is not None]
    if not values:
        return '<p>频谱数据不可用。</p>'
    low = math.floor(min(values) / 10) * 10
    high = math.ceil(max(values) / 10) * 10
    if high <= low:
        high = low + 10
    def points(name):
        result = []
        for hz, db in zip(centers, data[name]):
            if db is not None:
                x = 56 + 600 * math.log(hz / centers[0]) / math.log(centers[-1] / centers[0])
                y = 20 + 180 * (high - db) / (high - low)
                result.append(f'{x:.1f},{y:.1f}')
        return ' '.join(result)
    lines = ''.join(f'<line x1="56" x2="656" y1="{20 + 180*i/4}" y2="{20 + 180*i/4}" stroke="#efd5df"/>'
                    for i in range(5))
    labels = ''.join(f'<text x="48" y="{24 + 180*i/4}" text-anchor="end">{high - (high-low)*i/4:.0f}</text>'
                     for i in range(5))
    return (f'<svg viewBox="0 0 680 235" role="img" aria-label="处理前后平均频谱能量对比">'
            f'<g fill="#62505a" font-size="12">{lines}{labels}'
            '<text x="56" y="221">40 Hz</text><text x="630" y="221">16 kHz</text></g>'
            f'<polyline points="{points("before")}" fill="none" stroke="#817980" stroke-width="2"/>'
            f'<polyline points="{points("output")}" fill="none" stroke="#b32965" stroke-width="3"/></svg>')


def html_report(report, metrics, output_path):
    def table(rows):
        return ''.join('<tr>' + ''.join(f'<td>{escape(str(cell))}</td>' for cell in row) + '</tr>' for row in rows)
    filename = escape(Path(output_path).name)
    model = visual_payload(report, metrics, None, output_path)
    model.pop('path', None)  # 离线分享文件不需要本机完整路径与桌面实时滚动序列。
    if isinstance(model.get('visual', {}).get('pitch'), dict) and 'series' in model['visual']['pitch']:
        model['visual'] = dict(model['visual'], pitch={k: v for k, v in model['visual']['pitch'].items() if k != 'series'})
    serialized = json.dumps(model, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e')
    ui = Path(__file__).with_name('ui')
    css = (ui/'report.css').read_text(encoding='utf-8')
    script = (ui/'report.js').read_text(encoding='utf-8')
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SHADOWVOX 声音改造战报 · {filename}</title>
<style>{css}</style><body class="report-document"><main class="report-shell">
<header class="rp-toolbar"><span class="rp-title">{filename}</span>
<button id="export-png" class="rp-action" type="button">导出分享图</button></header>
<div class="rp-poster" id="report-poster"></div><p class="rp-feedback" id="report-status" role="status"></p>
<details class="rp-details"><summary>技术详情与测量口径</summary>
<div class="rp-detail-columns"><section><h2>处理记录</h2><table>{table(summary_rows(report, metrics))}</table></section>
<section><h2>处理参数</h2><table>{table(parameter_rows(report))}</table></section></div>
<p>{escape(metrics['source_note'])}</p>
<p>音高按共同有效帧比较音级偏差，保留演唱音区；节奏只比较匹配至同一原唱入点的前后结果。
音色比较原始干声与空间效果前的汇总人声，按活动段 RMS 电平归一；频段数值是全链路的相对能量变化，
不代表清晰度或空气感评分，也不是单项 EQ 的增益。声场取真实成品。</p></details>
</main><script>{script}</script><script>
const reportData = {serialized};
document.getElementById('report-poster').innerHTML = ShadowReport.svg(reportData);
document.getElementById('export-png').addEventListener('click', async event => {{
 const button = event.currentTarget, status = document.getElementById('report-status'); button.disabled = true;
 try {{ const url = await ShadowReport.png(reportData); const a = document.createElement('a');
 a.href = url; a.download = reportData.name.replace(/\\.wav$/i, '')+'.report.png'; a.click();
 status.textContent = '已发起 PNG 下载（1080×1440）'; }}
 catch (error) {{ status.textContent = '导出失败：'+error.message; }} finally {{ button.disabled = false; }}
}});
</script></body></html>'''
