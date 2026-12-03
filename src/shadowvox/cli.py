"""命令行入口：shadowvox 干声.wav 原曲.mp3 [选项]"""
import argparse
import json
import sys
from pathlib import Path

from . import AUTHOR, __version__
from .config import ALIGNMENT_LANGUAGES


def add_stem_arguments(parser):
    parser.add_argument('--reference-vocal', help='已分离的原唱人声（与 --instrumental 同用）')
    parser.add_argument('--instrumental', help='同一时间轴上的伴奏（与 --reference-vocal 同用）')


def add_lyrics_arguments(parser):
    parser.add_argument('--alignment-language', choices=ALIGNMENT_LANGUAGES, default='auto',
                        help='演唱语种：auto 自动识别（默认，含混合歌词），zh 普通话，en 英语，ja 日语，ko 韩语')
    parser.add_argument('--lyrics', type=Path, help='对应原曲版本的可选 LRC 歌词')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'workbench':
        from .agent_workbench import main as workbench
        return workbench(argv[1:])
    if argv and argv[0] == 'preset':
        from .preset_slots import main as preset_command
        return preset_command(argv[1:])
    if argv and argv[0] == 'vst':
        from .agent_audio import vst_cli
        return vst_cli(argv[1:])
    if argv and argv[0] == 'audition':
        from .agent_audio import audition
        return audition(argv[1:])
    if argv and argv[0] in ('desktop', 'batch', 'check-update'):
        return desktop_cli(argv)
    ap = argparse.ArgumentParser(
        prog="shadowvox",
        description="给一轨干声和原曲，自动按原唱音高修正并混成成品。",
        epilog="工作台会话：shadowvox workbench --help。手动预设槽：shadowvox preset --help。插件分配和编辑器：shadowvox vst --help。对照、等响、差值试听：shadowvox audition --help。桌面处理链：shadowvox desktop --help。批量处理：shadowvox batch --help。更新：shadowvox check-update。",
    )
    ap.add_argument('--version', action='version', version=f'ShadowVox {__version__} · {AUTHOR}')
    ap.add_argument("dry", help="干声文件（wav/mp3/flac…）")
    ap.add_argument("song", nargs='?', help="原曲成品（含伴奏与人声）")
    add_stem_arguments(ap)
    add_lyrics_arguments(ap)
    ap.add_argument("-o", "--out", help="输出成品路径（默认 out/<干声名>_autotuned.wav）")
    ap.add_argument("--strength", type=float, default=0.85,
                    help="修正力度 0~1，默认 0.85")
    ap.add_argument("--max-shift", type=float, default=700.0,
                    help="单帧最大移调音分，默认 700（7 个半音）")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="frame 模式偏移平滑窗(ms)，0=逐帧跟随；不代表自然度最佳")
    ap.add_argument("--pitch-mode", choices=["frame", "natural", "register"], default="frame",
                    help="frame=原逐帧模式；natural=音符中心修正实验（忽略 --smooth）")
    ap.add_argument("--vocal-gain", type=float, default=0.0,
                    help="修后干声额外增益(dB)，默认 0（对齐原唱响度）")
    ap.add_argument("--octave", choices=["auto", "match"], default="auto",
                    help="八度策略：auto=干声在自己音区修正（默认）；"
                         "match=整体搬到原唱音区，适合低/高八度跟唱")
    ap.add_argument("--no-rhythm", action="store_true",
                    help="关闭节奏对齐（register 模式仍可根据唱词匹配音高）")
    ap.add_argument("--rhythm-rate", type=float, default=0.10,
                    help="节奏对齐的局部时间伸缩上限，默认 0.10（10%%）。"
                         "调大跟得更紧但更容易听出拉伸，调小更自然但修得少")
    ap.add_argument("--sep-model", default="Kim_Vocal_2.onnx", help="人声分离模型")
    ap.add_argument("--no-denoise", action="store_true", help="关闭修音前的 AI 降噪")
    ap.add_argument("--dry-has-backing", action="store_true", help="从含伴奏的干声录音中先分离演唱人声")
    ap.add_argument("--mute-reference-gaps", action="store_true", help="按对齐后的原唱唱段静音空档干声")
    ap.add_argument("--no-mix", action="store_true", help="只输出修后干声，不与伴奏混音")
    ap.add_argument("--mix-effects", action="store_true", help="开启轻度 EQ、压缩、混响、伴奏避让与响度平衡")
    ap.add_argument("--master-density", type=float, metavar="0..1",
                    help="使用 ZL 母带密度压缩；0 关闭总线压缩，与 --mix-effects 同用")
    ap.add_argument("--no-cache", action="store_true", help="不复用分离缓存")
    ap.add_argument("--work", help="工作目录（分离缓存）")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    from .pipeline import Options, run, validate_reference
    try:
        validate_reference(a.song, a.reference_vocal, a.instrumental)
    except ValueError as exc:
        ap.error(str(exc))
    if a.master_density is not None and (not a.mix_effects or not 0. <= a.master_density <= 1.):
        ap.error('--master-density 需要 --mix-effects，范围为 0..1')

    log = (lambda *_: None) if a.quiet else (lambda m: print(m, flush=True))
    opts = Options(
        strength=a.strength,
        max_shift_cents=a.max_shift,
        smooth_ms=a.smooth,
        pitch_mode=a.pitch_mode,
        vocal_gain_db=a.vocal_gain,
        octave=a.octave,
        rhythm=not a.no_rhythm,
        rhythm_max_rate=a.rhythm_rate,
        separate_model=a.sep_model,
        reuse_stems=not a.no_cache,
        mix=not a.no_mix,
        mix_effects=a.mix_effects,
        master_density=a.master_density,
        denoise=not a.no_denoise,
        dry_has_backing=a.dry_has_backing,
        mute_reference_gaps=a.mute_reference_gaps,
        alignment_language=a.alignment_language,
    )
    try:
        report = run(a.dry, a.song, a.out, a.work, opts, log=log,
                     reference_vocal=a.reference_vocal, instrumental=a.instrumental, lyrics_path=a.lyrics)
    except Exception as e:
        print(f"失败: {e}", file=sys.stderr)
        return 1

    if not a.quiet:
        al = report.get("align", {})
        print("\n── 修音报告 ──")
        print(f"  干声 {report['dry_seconds']}s / 原曲 {report['song_seconds']}s")
        print(f"  浊音占比 干声 {report['dry_voiced_ratio']:.1%} / 原唱 {report['ref_voiced_ratio']:.1%}")
        print(f"  整体偏移 {al.get('offset_seconds', 0):+.2f}s（已自动对齐）")
        rh = report.get("rhythm") or {}
        if rh.get('language'):
            from .reporting import alignment_summary
            print(f'  歌声对齐 {alignment_summary(rh)}')
        elif rh.get("applied") and 'onset_pairs' in rh:
            print(f"  节奏对齐 入点 {rh['onset_pairs']} 个，原入点偏差 "
                  f"P50={rh['onset_dev_p50_ms']:.0f}ms / P90={rh['onset_dev_p90_ms']:.0f}ms"
                  f"（限速 {rh['max_rate']:.0%}）")
        elif rh:
            print("  节奏对齐 未应用（入点太少或素材不适配）")
        if report.get("octave_shift"):
            print(f"  八度搬运 {report['octave_shift']:+.0f} 个八度（--octave match）")
        print(f"  平均修正 {al.get('mean_abs_shift_cents', 0):.0f} 音分，"
              f"峰值 {al.get('max_abs_shift_cents', 0):.0f} 音分")
        print(f"  对齐置信度 {al.get('mean_confidence', 0):.2f}")
        print(f"  成品 {report.get('output', report['vocal_stem'])}")
    return 0


def desktop_cli(argv):
    """Same inputs, perceptual controls and versioned output as the workbench."""
    from .jobs import DEFAULT_PARAMS, run_batch

    mode, *args = argv
    ap = argparse.ArgumentParser(prog=f'shadowvox {mode}')
    if mode == 'check-update':
        from .updates import check_update
        ap.parse_args(args)
        result = check_update()
        print(json.dumps(result, ensure_ascii=False))
        return int(result['state'] in ('error', 'limited', 'unavailable'))
    if mode == 'desktop':
        ap.add_argument('dry', help='演唱干音')
        ap.add_argument('song', nargs='?', help='含原唱和伴奏的原曲')
    else:
        ap.add_argument('dry', nargs='*', help='共用参考音频的多个干音')
        ap.add_argument('--song', help='为多个干音指定同一首原曲')
        ap.add_argument('--manifest', type=Path, help='JSON 任务数组，每条包含 dry，以及 song 或 reference_vocal 和 instrumental')
    add_stem_arguments(ap)
    add_lyrics_arguments(ap)
    ap.add_argument('-o', '--output-dir', required=True, type=Path, help='版本化 WAV 和报告的输出目录')
    ap.add_argument('--work', help='工作目录（分离缓存）')
    ap.add_argument('--quiet', action='store_true', help='省略处理进度')
    ap.add_argument('--no-post', dest='mix_effects', action='store_false', help='关闭后期总开关')
    ap.add_argument('--dry-has-backing', action='store_true', help='先分离干音中混入的伴奏')
    from .agent_audio import FINE, EQ, assignments, plugin_routes, apply_slot
    ap.add_argument('--preset-slot', type=int, choices=range(1,10), help='Apply a saved desktop preset before CLI overrides')
    ap.add_argument('--vst', action='append', default=[], metavar='STAGE=PLUGIN.vst3',
                    help='Override declip, compression or deess for this render')
    ap.add_argument('--use-vst-profile', action='store_true', help='Apply enabled desktop plugin assignments')
    ap.add_argument('--fine', action='append', default=[], metavar='KEY=VALUE',
                    help='Repeatable fine control: ' + ', '.join(f'{k} {lo}..{hi}' for k, (lo, hi) in FINE.items()))
    ap.add_argument('--eq', action='append', default=[], metavar='BAND=DB',
                    help='Vocal EQ -6..6 dB: ' + ', '.join(EQ))
    ap.add_argument('--save-original-stems', action='store_true', help='Export the reference vocal and accompaniment')
    ap.add_argument('--save-processed-vocal', action='store_true', help='Export the processed dry vocal')
    from .presets import GENRE_NAMES
    ap.add_argument('--genre', choices=GENRE_NAMES, default='',
                    help='启用独立曲风配方（绕过五轴手动滑杆）')
    for key, title in (('correction', '修正'), ('beauty', '美化'), ('fusion', '融合'),
                       ('ratio', '比例'), ('mixdown', '混音')):
        ap.add_argument('--'+key, type=int, default=DEFAULT_PARAMS[key], metavar='-100..100' if key == 'ratio' else '0..100',
                        help=f'{title}（默认 {DEFAULT_PARAMS[key]}）')
    a = ap.parse_args(args)
    from .pipeline import validate_reference
    for key in ('correction', 'beauty', 'fusion', 'ratio', 'mixdown'):
        if not (-100 if key == 'ratio' else 0) <= getattr(a, key) <= 100:
            ap.error(f'--{key} 超出范围')
    params = {key: getattr(a, key) for key in DEFAULT_PARAMS}
    try:
        params.update(vst_effects=plugin_routes(a.vst,a.use_vst_profile), fine_tuning=assignments(a.fine, FINE), vocal_eq=assignments(a.eq, EQ),
                      save_original_stems=a.save_original_stems, save_processed_vocal=a.save_processed_vocal)
        if a.preset_slot is not None:
            if a.genre: ap.error('--preset-slot and --genre select different modes')
            apply_slot(a.preset_slot, params, args)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    if a.genre and a.fine:
        ap.error('--genre uses its own fine control recipe')
    if a.genre:
        params['genre_preset'] = a.genre
    if a.lyrics:
        params['lyrics_path'] = a.lyrics
    reference_keys = ('song', 'reference_vocal', 'instrumental')
    reference = {key: getattr(a, key) for key in reference_keys if getattr(a, key) is not None}
    if mode == 'batch' and a.manifest:
        if reference or a.dry:
            ap.error('--manifest 与命令行上的音频路径互斥')
        try:
            items = json.loads(a.manifest.read_text(encoding='utf-8-sig'))
            if not isinstance(items, list) or not items:
                raise ValueError('需要非空 JSON 数组')
            for item in items:
                if not isinstance(item, dict) or 'dry' not in item:
                    raise ValueError('每条任务需要 dry 路径和参考音频')
                paths = [key for key in ('dry', *reference_keys, 'lyrics_path') if key in item]
                if any(not isinstance(item[key], str) or not item[key] for key in paths):
                    raise ValueError('音频及 LRC 路径必须是非空字符串')
                validate_reference(*(item.get(key) for key in reference_keys))
                if 'dry_has_backing' in item and not isinstance(item['dry_has_backing'], bool):
                    raise ValueError('dry_has_backing 必须是布尔值')
                language = item.get('alignment_language', a.alignment_language)
                if not isinstance(language, str) or language not in ALIGNMENT_LANGUAGES:
                    raise ValueError(f'不支持的歌声语种：{language}')
                for key in paths:
                    item[key] = str(a.manifest.resolve().parent/item[key])
        except (OSError, ValueError) as exc:
            ap.error(f'任务清单无效：{exc}')
    else:
        if not a.dry:
            ap.error('请提供 --manifest，或指定干音和参考音频')
        try:
            validate_reference(a.song, a.reference_vocal, a.instrumental)
        except ValueError as exc:
            ap.error(str(exc))
        dry_paths = [a.dry] if mode == 'desktop' else a.dry
        items = [dict(dry=dry, **reference) for dry in dry_paths]
    log = (lambda _: None) if a.quiet else (lambda message: print(message, flush=True))

    def show(result):
        if result['state'] == 'running':
            log(f'处理 {result["index"]+1}/{len(items)}')
        else:
            print(json.dumps(result, ensure_ascii=False), flush=True)

    try:
        results = run_batch(items, a.output_dir, params, work=a.work, log=log, update=show)
    except KeyboardInterrupt:
        return 130
    return int(any(result['state'] != 'done' for result in results))
