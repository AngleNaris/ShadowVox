"""傻瓜式修音主流程：原曲 → 分离 → 双轨 F0 → 对齐映射 → 重合成 → 混音落盘。"""
import hashlib
import json
import time
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from . import __version__, audio, config as C
from .align import estimate_shift, apply_shift
from . import rhythm
from .f0 import FcpeExtractor
from .separate import separate_song, isolate_dry, DEFAULT_MODEL
from .signalsmith import ENGINE
from .vocoder import Vocoder


@dataclass
class Options:
    strength: float = 0.85          # 修正力度 0..1
    max_shift_cents: float = 700.0  # 单帧最大移调
    smooth_ms: float = 0.0          # frame 模式平滑窗；0=逐帧跟随，不代表自然度最佳
    pitch_mode: str = "frame"       # natural 为保留音符内形状的实验模式
    register_detail: float = 0.0    # 高档缩短音高中心窗口，覆盖可信短音
    vocal_gain_db: float = 0.0      # 修后干声相对原唱响度的额外增益
    octave: str = "auto"            # auto=折叠到干声自身音区 | match=跟原唱同音区（可整体升降八度）
    rhythm: bool = True             # 入点级节奏对齐（跟原唱对齐，只修入点，不逐字硬贴）
    rhythm_max_rate: float = 0.10   # 局部时间伸缩上限，10%=最多拉伸/压缩 10%
    rhythm_mode: str = "full"       # Signalsmith 受限变时 | guarded 历史入点对照
    alignment_backend: str = "hubertfa_zh"
    separate_model: str = DEFAULT_MODEL
    reuse_stems: bool = True
    mix: bool = True
    mix_effects: bool = False      # GUI 开关：EQ/轻压缩/混响/避让；伴奏合并独立于此
    comparison: bool = False       # 桌面试听：额外保存未经局部节奏/音高校正的同伴奏版本
    renderer: str = ENGINE         # Signalsmith | 实验对照 vocoder、psola
    denoise: bool = True           # 修音前使用已试听确认的 AI 温和降噪
    mix_space: float = 1.0         # 混响与延时发送的共同倍率
    denoise_strength: float = 1.0  # 原始干声与温和降噪结果之间的比例
    declip: bool = True
    rhythm_strength: float = 1.0
    mix_lowcut_hz: float = 75.0
    mix_eq: float = 1.0
    mix_compression: float = 1.0
    mix_deess: float = 1.0
    mix_harmonics: float = 1.0
    mix_reverb: float = 1.0
    mix_delay: float = 1.0
    mix_duck: float = 1.0
    target_lufs: float = -16.0
    true_peak_ceiling: float = -1.5
    master_density: float | None = None
    dry_has_backing: bool = False
    mute_reference_gaps: bool = False
    fixed_master: bool = False
    large_note_limit_cents: float | None = None
    genre_preset: str = ''
    mix_profile: dict | None = None
    auto_key_shift: bool = True     # 自动检测干声与原曲整半音异调并同步移调伴奏与参考音高
    partial_fadeout: bool = True    # 干声仅演唱前半段时，在末尾预留缓冲并平滑淡出整曲
    alignment_language: str = 'zh'
    vst_effects: dict | None = None
    vocal_eq: dict | None = None

    @property
    def full_alignment_backend(self):
        return 'multilingual' if self.alignment_language != 'zh' else self.alignment_backend

    @property
    def needs_pitch_mapping(self):
        return (self.rhythm_mode == 'full' and self.full_alignment_backend in ('hubertfa_zh', 'multilingual')
                and self.pitch_mode == 'register' and self.strength > 0)

    @property
    def uses_full_alignment(self):
        return self.rhythm_mode == 'full' and (bool(self.rhythm and self.rhythm_strength) or self.needs_pitch_mapping)


def _detect_octave(dry_f0, ref_f0, move_seconds):
    """估计干声相对原唱的整体八度差（负数=干声更低）。

    move_seconds 是「干声需移动的量」（正=延后），与 estimate_shift 同语义：
    dry[j] 对应 ref[j + move]，因此 ref 侧下标为 j + lag。
    """
    lag = int(round(move_seconds * C.F0_FRAME_RATE))
    idx = np.arange(len(dry_f0)) + lag
    ok = (dry_f0 > 0) & (idx >= 0) & (idx < len(ref_f0))
    if ok.sum() < 50:
        return 0.0
    r = ref_f0[np.clip(idx, 0, len(ref_f0) - 1)][ok]
    d = dry_f0[ok]
    ok2 = r > 0
    if ok2.sum() < 50:
        return 0.0
    return float(np.median(np.log2(r[ok2] / d[ok2])))


def _key(*paths):
    h = hashlib.sha1()
    for p in paths:
        st = Path(p).stat()
        h.update(f"{Path(p).name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:12]


def _load_or_separate(song_path, work_dir, model, reuse, log):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tag = _key(song_path)[:8]
    vpath = work_dir / f"vocals_{tag}.wav"
    ipath = work_dir / f"inst_{tag}.wav"

    if reuse and vpath.exists() and ipath.exists():
        vocal, inst = audio.load_mono(vpath, C.VOC_SR), audio.load(ipath, sr=C.VOC_SR, channels=2)[0]
        # 缓存校验：人声轨必须真有能量且与原曲同量级；上次跑挂留下的残次品要重算
        if _stems_ok(vocal, inst, song_path):
            log("[分离] 复用缓存")
            return vocal, inst
        log("[分离] 缓存不可用，重新分离")

    t0 = time.time()
    stems = separate_song(song_path, work_dir, model=model, log=log)
    vocal = stems["vocals"]
    inst = stems["instrumental"]
    if inst is None:
        song = audio.load(song_path, sr=C.VOC_SR, channels=2)[0]
        n = min(song.shape[1], len(vocal))
        inst = song[:, :n] - np.vstack([vocal[:n], vocal[:n]])
    # Keep the same samples for the first job and later jobs reusing this reference.
    sf.write(vpath, vocal, C.VOC_SR, subtype='FLOAT')
    sf.write(ipath, inst.T, C.VOC_SR, subtype='FLOAT')
    log(f"[分离] 完成 {time.time() - t0:.1f}s")
    return vocal, inst


def _stems_ok(vocal, inst, song_path):
    """缓存完整性校验：长度接近原曲、人声/伴奏都有能量，且两者不高度相关。"""
    try:
        song = audio.load(song_path, sr=C.VOC_SR, channels=2)[0]
    except Exception:
        return True                     # 原曲读不了就别拦着，交给后面的步骤报错
    want = song.shape[1]
    if abs(len(vocal) - want) > C.VOC_SR * 2 or inst.shape[1] < want * 0.9:
        return False
    v, i = audio.rms(vocal), audio.rms(inst.mean(axis=0))
    if v < 1e-4 or i < 1e-4:
        return False
    # 分离失败时人声轨常等于原曲（相关系数接近 1），正常分离应在 0.5 以下
    n = min(len(vocal), song.shape[1])
    ref = song.mean(axis=0)[:n]
    seg = vocal[:n]
    if np.std(seg) < 1e-9 or np.std(ref) < 1e-9:
        return False
    return abs(float(np.corrcoef(seg, ref)[0, 1])) < 0.9


def render_waveform(vocal, sr, shift, renderer, *, f0=None, checkpoint=None):
    if renderer == "psola":
        from .psola import render
        return render(vocal, sr, shift)
    if renderer == ENGINE:
        from .signalsmith import render_pitch
        return render_pitch(vocal, shift, sr, f0=f0, checkpoint=checkpoint)
    raise ValueError(f"未知渲染器: {renderer}")


def validate_reference(song, reference_vocal, instrumental):
    if song and not (reference_vocal or instrumental):
        return
    if not song and reference_vocal and instrumental:
        return
    raise ValueError('请提供原曲，或同时提供原唱人声和伴奏')


def run(dry_path, song_path=None, out_path=None, work_dir=None, opts=None, log=print, capture=None,
        *, reference_vocal=None, instrumental=None, capture_vocal_mix=False, lyrics_path=None, checkpoint=None):
    opts = opts or Options()
    if opts.alignment_language not in C.ALIGNMENT_LANGUAGES:
        raise ValueError(f'不支持的歌声语种：{opts.alignment_language}')
    if opts.alignment_backend != opts.full_alignment_backend:
        opts = replace(opts, alignment_backend=opts.full_alignment_backend)
    if opts.fixed_master and not opts.genre_preset:
        from .mastering import TARGET_LUFS, TRUE_PEAK_CEILING
        opts = replace(opts, target_lufs=TARGET_LUFS, true_peak_ceiling=TRUE_PEAK_CEILING)
    validate_reference(song_path, reference_vocal, instrumental)
    dry_path = Path(dry_path)
    if song_path:
        song_path = Path(song_path)
        source_path = song_path
        reference = {'song': str(song_path)}
        inputs = (dry_path, song_path)
    else:
        source_path = Path(reference_vocal)
        instrumental = Path(instrumental)
        reference = {'reference_vocal': str(source_path), 'instrumental': str(instrumental)}
        inputs = (dry_path, source_path, instrumental)
    out_path = Path(out_path) if out_path else C.OUT_DIR / f"{dry_path.stem}_autotuned.wav"
    work_dir = Path(work_dir) if work_dir else C.WORK_DIR / source_path.stem
    report = {"app_version": __version__, "dry": str(dry_path), **reference, "options": asdict(opts)}
    vst_effects = report['options'].pop('vst_effects') or {}
    if not 0 <= opts.strength <= 1:
        raise ValueError("修音强度必须在 0 到 1 之间")
    if not 0 <= opts.mix_space <= 2:
        raise ValueError("空间感必须在 0% 到 200% 之间")
    if not 0 <= opts.denoise_strength <= 1 or not 0 <= opts.rhythm_strength <= 1:
        raise ValueError("降噪及节奏强度必须在 0% 到 100% 之间")
    targets=(out_path,out_path.with_name(out_path.stem+"_vocal.wav"),out_path.with_suffix('.report.json'))
    if opts.comparison:
        targets += (out_path.with_name(out_path.stem+'_before.wav'),)
    input_paths = {p.resolve() for p in inputs}
    if any(p.resolve() in input_paths for p in targets):
        raise ValueError("输出不能覆盖输入音频")
    if out_path.suffix.lower() != ".wav":
        raise ValueError("成品输出请使用 .wav 扩展名")
    t_all = time.time()

    log("[1/6] 读取干声")
    dry = audio.load_mono(dry_path, C.VOC_SR)
    original_dry = dry.copy() if opts.comparison else None
    report["dry_separation"] = {"enabled":False}
    if opts.dry_has_backing:
        log('[干声分离] 从输入录音提取演唱人声')
        dry, cached = isolate_dry(dry_path,work_dir,len(dry),opts.reuse_stems,log)
        report["dry_separation"] = {"enabled":True,"model":DEFAULT_MODEL,"cache_hit":cached}
    if capture is not None:
        capture['dry_input'] = dry.copy()
    report["dry_seconds"] = round(len(dry) / C.VOC_SR, 2)
    from .repair import prepare_vocal
    dry, report['declip'] = prepare_vocal(dry, C.VOC_SR, opts.declip, vst_effects.get('declip'), checkpoint=checkpoint)
    if plugin := report['declip'].get('vst3'):
        log(f"[修复] 削波修复使用 VST3 · {plugin['name']}")
    elif report['declip']['applied']:
        log("[修复] 修复明显的数字削波")
    if capture is not None:
        capture['dry_before_denoise'] = dry.copy()
    if opts.denoise and opts.denoise_strength:
        from .denoise import process as denoise
        log("[降噪] AI 温和降噪")
        cleaned = denoise(dry, C.VOC_SR)
        if capture is not None:
            capture['denoised_dry'] = cleaned.copy()
        dry = cleaned if opts.denoise_strength == 1 else dry + (cleaned - dry) * opts.denoise_strength
        report["denoise"] = {"enabled": True, "model": "DeepFilterNet3", "attenuation_limit_db": 12,
                             "strength": opts.denoise_strength}
    else:
        report["denoise"] = {"enabled": False}

    if song_path:
        log("[2/6] 分离原曲")
        ref_vocal, inst = _load_or_separate(song_path, work_dir, opts.separate_model,
                                            opts.reuse_stems, log)
    else:
        log("[2/6] 读取原唱人声和伴奏")
        ref_vocal = audio.load_mono(source_path, C.VOC_SR)
        inst, _ = audio.load(instrumental, sr=C.VOC_SR, channels=2)
        if len(ref_vocal) < inst.shape[1]:
            ref_vocal = np.pad(ref_vocal, (0, inst.shape[1] - len(ref_vocal)))
        elif len(ref_vocal) > inst.shape[1]:
            inst = np.pad(inst, ((0, 0), (0, len(ref_vocal) - inst.shape[1])))
    if capture is not None:
        capture['reference_original'] = ref_vocal.copy()
        capture['inst_original'] = inst.copy() if inst is not None else None
    n = min(len(dry), len(ref_vocal))
    report["song_seconds"] = round(len(ref_vocal) / C.VOC_SR, 2)
    report["dry_vs_song_ratio"] = round(len(dry) / max(1, len(ref_vocal)), 3)

    log("[3/6] 提取双轨音高")
    fcpe = FcpeExtractor()
    input_f0 = dry_f0 = fcpe.extract(dry, C.VOC_SR)
    ref_f0 = fcpe.extract(ref_vocal, C.VOC_SR)
    if opts.mute_reference_gaps or capture is not None:
        from .vocal_gate import reference_intervals, source_melody_intervals
        singing_intervals = reference_intervals(ref_vocal,ref_f0,C.VOC_SR)
        source_singing = source_melody_intervals(dry_f0,len(dry),C.VOC_SR)
        if capture is not None:
            capture['reference_singing'] = singing_intervals
            capture['source_singing'] = source_singing
    if capture is not None:
        capture['input_f0'] = dry_f0.copy()
    report["dry_voiced_ratio"] = round(float((dry_f0 > 0).mean()), 3)
    report["ref_voiced_ratio"] = round(float((ref_f0 > 0).mean()), 3)

    # 节奏对齐：以原唱入点为锚，只修入点，句内时值靠平滑过渡保住。
    # 放在音高之前：时间轴一改，音高曲线必须重提，否则音高与波形错位。
    # 未开启节奏处理时保持原位置，不能靠音高相似度暗中平移或裁掉开头。
    onset_offset = 0.0
    before_move = None
    pitch_reference = {}
    reference_shift = 0.
    rhythm_pieces = None
    rhythm_amount = opts.rhythm_strength if opts.rhythm else 0.
    backend = opts.full_alignment_backend
    lyrics = ()
    if lyrics_path:
        from .lyric_anchors import read_lrc
        lyric_status = {'file': Path(lyrics_path).name, 'status': 'unused', 'detail': '当前处理未使用 LRC'}
        report['lyrics'] = lyric_status
        try:
            lyrics = read_lrc(lyrics_path)
        except (OSError, ValueError):
            lyric_status.update(status='fallback', detail='无法读取有效的 LRC 歌词，使用自动识别')
            log(f"[歌词] {lyric_status['detail']}")
        if capture is not None:
            capture['lyrics'] = lyrics
    if opts.uses_full_alignment:
        from .full_align import align, pitch_mapping
        alignment_capture = capture if capture is not None else {}
        log('[节奏] 建立原唱对应')
        dry, rstat = align(dry, ref_vocal, C.VOC_SR, log=log,
                           strength=rhythm_amount, capture=alignment_capture,
                           max_rate=opts.rhythm_max_rate, backend=backend,
                           offset_hint=-rhythm.wide_onset_offset(dry_f0,ref_f0) if (backend == 'hubertfa_zh' or opts.alignment_language == 'auto') else 0.,
                           lyrics=lyrics, dry_f0=dry_f0, ref_f0=ref_f0, language=opts.alignment_language)
        report["rhythm"] = rstat
        effective_backend = alignment_capture['rhythm_plan'].get('backend', backend)
        report['options']['alignment_backend'] = effective_backend
        if lyrics and effective_backend in ('hubertfa_zh', 'multilingual'):
            windows = rstat.get('lrc_windows', 0)
            if windows:
                lyric_status.update(status='used', detail=f'采用 LRC 辅助定位（{windows} 段）', windows=windows)
            else:
                detail = ('LRC 与音频匹配证据不足，使用自动识别' if not rstat.get('lyric_error')
                          else '唱词识别不可用，未采用 LRC')
                lyric_status.update(status='fallback', detail=detail)
            log(f"[歌词] {lyric_status['detail']}")
        rhythm_pieces = alignment_capture['rhythm_pieces']
        reference_shift = rstat.get("reference_shift_seconds", 0.)
        if reference_shift:
            front = round(reference_shift * C.VOC_SR)
            ref_vocal = np.pad(ref_vocal, (front, 0))
            inst = np.pad(inst, ((0, 0), (front, 0)))
            ref_f0 = np.r_[np.zeros(round(reference_shift * C.F0_FRAME_RATE), dtype=ref_f0.dtype), ref_f0]
        onset_offset = 0.0              # 已在原唱时间线上
        before_move = rstat["median_offset_seconds"] + reference_shift
        dry_f0 = fcpe.extract(dry, C.VOC_SR)
        reference_times, reference_valid = pitch_mapping(rhythm_pieces,
            alignment_capture['rhythm_plan'], len(dry_f0), C.F0_FRAME_RATE)
        key_shift_info = {"applied": False, "semitones": 0}
        if opts.auto_key_shift:
            from .key_shift import detect_key_shift, transpose_audio, transpose_f0
            key_shift_info = detect_key_shift(
                dry_f0, ref_f0, reference_times=reference_times,
                reference_valid=reference_valid, fps=C.F0_FRAME_RATE)
            if key_shift_info["applied"]:
                semi = key_shift_info["semitones"]
                log(f"[调性] 检测到干声相对原曲偏移 {semi:+d} 半音，自动移调伴奏与参考音高"
                    f"（偏差 {key_shift_info['before_error_cents']:.0f} → {key_shift_info['after_error_cents']:.0f} 音分）")
                ref_f0 = transpose_f0(ref_f0, semi)
                if inst is not None:
                    inst = transpose_audio(inst, C.VOC_SR, semi)
                    if capture is not None:
                        capture['inst_original'] = inst.copy()
        report["key_shift"] = key_shift_info
        acoustic_added = 0
        if effective_backend != 'multilingual' or (rhythm_amount > 0 and alignment_capture['rhythm_plan'].get('anchors')):
            from .align import augment_pitch_correspondence
            reference_times, reference_valid, acoustic_added = augment_pitch_correspondence(
                dry_f0, ref_f0, reference_times, reference_valid, fps=C.F0_FRAME_RATE)
        pitch_reference = dict(reference_times=reference_times, reference_valid=reference_valid)
        report['pitch_reference'] = {'basis': 'independent_correspondence',
            'trusted_seconds': round(float(reference_valid.sum()) / C.F0_FRAME_RATE, 3),
            'voiced_trusted_frames': int(np.sum(reference_valid & (dry_f0 > 0))),
            'acoustic_fallback_frames': int(acoustic_added)}
        if capture is not None:
            capture['pitch_reference'] = pitch_reference
    elif opts.rhythm and opts.rhythm_strength:
        log('[节奏] 检查可靠起音并匹配节奏')
        dry, rstat = rhythm.align_to_reference(
            dry, dry_f0, ref_f0, C.VOC_SR, max_rate=opts.rhythm_max_rate, log=log)
        report["rhythm"] = rstat
        # 固定经核验的整体录音偏移；局部变时后重估会挪动应保护的片段。
        onset_offset = rstat.get("placement_offset_seconds")
        if rstat.get("applied"):
            dry_f0 = fcpe.extract(dry, C.VOC_SR)
            # 时间轴已变，偏移必须在新波形上重测，否则摆放会沿用旧值
            if onset_offset is None:
                onset_offset = rhythm.onset_offset(dry_f0, ref_f0)
            report["rhythm"]["offset_after_seconds"] = round(onset_offset, 4)
    if "key_shift" not in report:
        key_shift_info = {"applied": False, "semitones": 0}
        if opts.auto_key_shift:
            from .key_shift import detect_key_shift, transpose_audio, transpose_f0
            key_shift_info = detect_key_shift(
                dry_f0, ref_f0, offset_seconds=onset_offset or 0.0, fps=C.F0_FRAME_RATE)
            if key_shift_info["applied"]:
                semi = key_shift_info["semitones"]
                log(f"[调性] 检测到干声相对原曲偏移 {semi:+d} 半音，自动移调伴奏与参考音高")
                ref_f0 = transpose_f0(ref_f0, semi)
                if inst is not None:
                    inst = transpose_audio(inst, C.VOC_SR, semi)
                    if capture is not None:
                        capture['inst_original'] = inst.copy()
        report["key_shift"] = key_shift_info
    report["dry_seconds_after_rhythm"] = round(len(dry) / C.VOC_SR, 2)
    if capture is not None:
        capture['aligned_dry'] = dry.copy()
        capture['dry_f0'] = dry_f0.copy()
        capture['ref_f0'] = ref_f0.copy()

    log("[4/6] 对齐与音高映射")
    # 摆放偏移与音高映射必须用同一个 offset，否则音高修正会参考错位的帧
    # （实测青花瓷：两者错开 40ms，音准从 24 恶化到 40 音分）
    res = estimate_shift(dry_f0, ref_f0, strength=opts.strength,
                         max_shift_cents=opts.max_shift_cents,
                         smooth_ms=opts.smooth_ms,
                         pitch_mode=opts.pitch_mode,
                         register_detail=opts.register_detail,
                         large_note_limit_cents=opts.large_note_limit_cents,
                         offset_override=onset_offset, **pitch_reference)

    # 八度策略：默认 auto 只在干声本音区内修正（保留演唱者音色）；
    # match 会把干声整体搬到原唱音区，适合“低八度/高八度跟唱”。
    src_f0 = dry_f0
    octave_delta = 0.0
    if opts.octave == "match":
        od = _detect_octave(dry_f0, ref_f0, res.offset_seconds)
        octave_delta = float(np.rint(od))
        if octave_delta != 0.0:
            log(f"[4/6] 干声与原唱相差 {octave_delta:+.0f} 个八度，整体搬运后重新对齐")
            src_f0 = np.where(dry_f0 > 0, dry_f0 * (2.0 ** octave_delta), 0.0).astype(np.float32)
            res = estimate_shift(src_f0, ref_f0, strength=opts.strength,
                                 max_shift_cents=opts.max_shift_cents,
                                 smooth_ms=opts.smooth_ms,
                                 pitch_mode=opts.pitch_mode,
                                 register_detail=opts.register_detail,
                                 large_note_limit_cents=opts.large_note_limit_cents,
                                 offset_override=onset_offset, **pitch_reference)
    report["octave_shift"] = octave_delta

    # 完整模式使用独立对应证据；旧 guarded 模式仍沿用其拒绝区域。
    protected = [] if pitch_reference else report.get("rhythm",{}).get("protected_intervals_seconds",[])
    for start,end in protected:
        res.shift_cents[round(start*C.F0_FRAME_RATE):round(end*C.F0_FRAME_RATE)] = 0
        res.confidence[round(start*C.F0_FRAME_RATE):round(end*C.F0_FRAME_RATE)] = 0
    # 原曲结束后的保留人声没有可用参考，不能沿用最后一个音高。
    if not pitch_reference:
        res.shift_cents[round(len(ref_vocal) / C.VOC_SR * C.F0_FRAME_RATE):] = 0
    selected = src_f0 > 0
    res.stats["mean_abs_shift_cents"] = float(np.mean(np.abs(res.shift_cents[selected]))) if selected.any() else 0.
    res.stats["max_abs_shift_cents"] = float(np.max(np.abs(res.shift_cents),initial=0))
    res.stats["mean_confidence"] = float(res.confidence[selected].mean()) if selected.any() else 0.

    corr_f0 = apply_shift(src_f0, res.shift_cents)
    report["align"] = {k: round(v, 3) if isinstance(v, float) else v
                       for k, v in res.stats.items()}
    if capture is not None:
        capture['shift_cents'] = res.shift_cents.copy()

    log("[5/6] 修正人声")
    if opts.renderer == "vocoder":
        vocal = Vocoder().synth(dry, corr_f0, progress=lambda p: log(f"[合成] {p:.0%}"))
    else:
        # 波形类渲染器只接受相对移调；含 match 模式的整体八度搬移。
        voiced = (dry_f0 > 0) & (corr_f0 > 0)
        total = np.zeros(len(dry_f0))
        total[voiced] = 1200 * np.log2(corr_f0[voiced] / dry_f0[voiced])
        if opts.renderer == ENGINE:
            from .signalsmith import smooth_render_shift
            total = smooth_render_shift(total, f0=dry_f0)
        vocal = render_waveform(dry, C.VOC_SR, total, opts.renderer, f0=dry_f0)
    report["synth_seconds"] = round(len(vocal) / C.VOC_SR, 2)

    log("[6/6] 混音落盘")
    # _place 的偏移方向与音高检测相反，静音区间仍以未移动的原唱为基准。
    move = -(res.offset_seconds if onset_offset is None else onset_offset)
    report['reference_gap_mute'] = {'enabled':False}
    if opts.mute_reference_gaps or capture is not None:
        from .vocal_gate import keep_intervals
        candidates = source_singing
        if not rhythm_pieces and report.get('rhythm', {}).get('applied'):
            candidates = source_melody_intervals(dry_f0,len(dry),C.VOC_SR)
        gate, reference_gate = keep_intervals(singing_intervals, candidates, C.VOC_SR, pieces=rhythm_pieces,
            move=move, reference_shift=reference_shift,
            protected=report.get('rhythm', {}).get('vocal_preserve_intervals_seconds', ()))
        if capture is not None:
            capture['gap_keep_intervals'] = gate
    if opts.mute_reference_gaps:
        from .vocal_gate import mute_gaps
        start = round(move*C.VOC_SR)
        vocal, kept = mute_gaps(vocal,gate,C.VOC_SR,start)
        reference_kept = sum(max(0, min(start+len(vocal), b)-max(start, a)) for a,b in reference_gate)
        report['reference_gap_mute'] = {'enabled':True,'singing_intervals':len(singing_intervals),
                                       'muted_seconds':round((len(vocal)-kept)/C.VOC_SR,3),
                                       'retained_outside_reference_seconds':round((kept-reference_kept)/C.VOC_SR,3)}
    spf = int(round(C.VOC_SR / C.F0_FRAME_RATE))
    nf = min(len(ref_f0), len(ref_vocal) // spf)
    vmask = np.repeat(ref_f0[:nf] > 0, spf)
    ref_voiced = ref_vocal[: len(vmask)][vmask]
    ref_voiced_rms = audio.rms(ref_voiced) or audio.rms(ref_vocal)
    # 两侧统一按有声活动段 RMS 标定，消除静音占比和空档开关差异带来的音量偏差。
    dnf = min(len(dry_f0), len(vocal) // spf)
    dmask = np.repeat(dry_f0[:dnf] > 0, spf) if dnf > 0 else np.zeros(0, dtype=bool)
    if len(dmask):
        active_samples = vocal[:len(dmask)][dmask & (np.abs(vocal[:len(dmask)]) > 1e-4)]
    else:
        active_samples = np.zeros(0, dtype=np.float32)
    unscaled_rms = audio.rms(active_samples) if active_samples.size >= spf * 5 else audio.rms(vocal)
    if unscaled_rms > 1e-9 and ref_voiced_rms > 1e-9:
        norm_gain = float(np.clip(ref_voiced_rms / unscaled_rms, 10 ** (-18. / 20.), 10 ** (18. / 20.)))
        vocal = (vocal * norm_gain).astype(np.float32)
    else:
        norm_gain = 1.
    if capture is not None:
        capture['vocal_normalization'] = norm_gain
    vocal = vocal * (10 ** (opts.vocal_gain_db / 20.0))
    report["vocal_rms_dbfs"] = round(20 * np.log10(max(audio.rms(vocal), 1e-9)), 1)

    song_len = inst.shape[1] if inst is not None else len(ref_vocal)
    # 原唱缺失内容时，保留的演唱可能超出原曲末尾；伴奏补静音而不是截字。
    if opts.uses_full_alignment and len(vocal) > song_len:
        song_len = len(vocal)
        if inst is not None:
            inst = np.pad(inst, ((0, 0), (0, song_len - inst.shape[1])))
    total = max(song_len, len(vocal) + int(abs(move) * C.VOC_SR))
    if inst is not None:
        total = max(total, inst.shape[1])
    placed = _place(vocal, move, total, C.VOC_SR)
    if len(placed) > song_len:
        trimmed = (len(placed) - song_len) / C.VOC_SR
        placed = placed[:song_len]
        report["vocal_trimmed_seconds"] = round(trimmed, 2)

    fade_plan = {"applied": False}
    if opts.partial_fadeout and inst is not None:
        from .ending import plan_partial_fadeout, apply_fadeout
        fade_plan = plan_partial_fadeout(placed, ref_vocal, C.VOC_SR)
        if fade_plan["applied"]:
            log(f"[淡出] 干声唱至 {fade_plan['last_vocal_seconds']:.1f}s（原唱至 {fade_plan['ref_last_vocal_seconds']:.1f}s），"
                f"保留 {fade_plan['buffer_seconds']:.1f}s 缓冲后平滑淡出至 {fade_plan['end_seconds']:.1f}s")
    report["partial_fadeout"] = {k: v for k, v in fade_plan.items() if k != "end_samples"}
    trim_samples = fade_plan["end_samples"] if fade_plan["applied"] else None

    if capture is not None:
        capture.update(inst=inst.copy() if inst is not None else None, vocal=placed.copy(),
                       reference=ref_vocal.copy(), move=move, ref_voiced_rms=ref_voiced_rms,
                       options=asdict(opts))
        log('[报告] 分析实际修正后人声')
        capture['rendered_f0'] = fcpe.extract(placed, C.VOC_SR)

    vocal_path = out_path.with_name(out_path.stem + "_vocal.wav")
    vocal_path.parent.mkdir(parents=True, exist_ok=True)
    vocal_out = placed
    if trim_samples is not None:
        from .ending import apply_fadeout
        vocal_out = apply_fadeout(placed[:trim_samples], C.VOC_SR, fade_plan["fade_seconds"])
        if capture is not None:
            capture['vocal'] = vocal_out.copy()
            if capture.get('inst_original') is not None:
                capture['inst_original'] = apply_fadeout(
                    capture['inst_original'][:, :trim_samples], C.VOC_SR, fade_plan["fade_seconds"])
    sf.write(vocal_path, vocal_out, C.VOC_SR, subtype='FLOAT')

    if opts.comparison and inst is not None:
        original = audio.match_rms(original_dry, ref_voiced_rms)
        original *= 10 ** (opts.vocal_gain_db / 20.0)
        original = _place(original, move if before_move is None else before_move, song_len, C.VOC_SR)
        before = inst[:, :song_len] + original[None, :]
        if trim_samples is not None:
            from .ending import apply_fadeout
            before = apply_fadeout(before[:, :trim_samples], C.VOC_SR, fade_plan["fade_seconds"])
        before *= min(1., 10**(-1.5/20) / max(audio.peak(before), 1e-9))
        before_path = out_path.with_name(out_path.stem + '_before.wav')
        audio.save(before_path, before, C.VOC_SR)
        report['comparison_before'] = str(before_path)
        report['comparison_global_move_seconds'] = float(move if before_move is None else before_move)

    if opts.mix and inst is not None:
        stereo = np.vstack([placed, placed])
        n_mix = min(stereo.shape[1], inst.shape[1])
        if opts.mix_effects:
            from .mixing import enhance
            log("[混音] 人声质感、原唱比例参考与空间效果")
            mixed, effect_stats = enhance(placed[:n_mix],inst[:,:n_mix],C.VOC_SR,space=opts.mix_space,
                lowcut_hz=opts.mix_lowcut_hz,eq=opts.mix_eq,compression=opts.mix_compression,
                deessing=opts.mix_deess,harmonics=opts.mix_harmonics,reverb=opts.mix_reverb,
                delay_amount=opts.mix_delay,duck=opts.mix_duck,
                reference_vocal=ref_vocal[:n_mix],vocal_gain_db=opts.vocal_gain_db,capture=capture,
                capture_vocal_mix=capture_vocal_mix,profile=opts.mix_profile,vocal_f0=corr_f0,
                vst_effects=vst_effects,checkpoint=checkpoint,vocal_eq=opts.vocal_eq)
            report["mixing"] = effect_stats
        else:
            mixed = inst[:, :n_mix] + stereo[:, :n_mix]
            if capture is not None and capture_vocal_mix:
                capture['vocal_mix'] = stereo[:, :n_mix]
            report["mixing"] = {"enabled":False}
        if trim_samples is not None:
            from .ending import apply_fadeout
            end_n = min(trim_samples, mixed.shape[1])
            mixed = mixed[:, :end_n]
            if capture is not None and capture_vocal_mix and 'vocal_mix' in capture:
                capture['vocal_mix'] = apply_fadeout(
                    capture['vocal_mix'][:, :end_n], C.VOC_SR, fade_plan["fade_seconds"])
        if opts.fixed_master:
            from .mastering import finalize, write_output
            log("[母带] C+ 响度校准与真峰值限幅")
            mixed, master_stats = finalize(mixed, C.VOC_SR, (opts.master_density or 0.) if opts.mix_effects else 0.,
                                           target_lufs=opts.target_lufs, true_peak_ceiling=opts.true_peak_ceiling)
            if trim_samples is not None:
                from .ending import apply_fadeout
                mixed = apply_fadeout(mixed, C.VOC_SR, fade_plan["fade_seconds"])
            write_output(out_path, mixed, C.VOC_SR, master_stats, true_peak_ceiling=opts.true_peak_ceiling)
            report['mixing'].update(master_stats)
        else:
            if opts.mix_effects:
                from .mixing import master
                mixed, master_stats = master(mixed,C.VOC_SR,target_lufs=opts.target_lufs,
                                             true_peak_ceiling=opts.true_peak_ceiling,apply_glue=True,
                                             density=opts.master_density)
                report['mixing'].update(master_stats)
            if trim_samples is not None:
                from .ending import apply_fadeout
                mixed = apply_fadeout(mixed, C.VOC_SR, fade_plan["fade_seconds"])
            pk = audio.peak(mixed)
            ceiling = 10 ** (-1.0 / 20.0)
            if pk > ceiling:
                mixed = mixed * (ceiling / pk)
                report['peak_limited_db'] = round(float(20 * np.log10(ceiling / pk)), 2)
            audio.save(out_path, mixed, C.VOC_SR)
        report["output"] = str(out_path)
    report["vocal_stem"] = str(vocal_path)
    report["elapsed_seconds"] = round(time.time() - t_all, 1)

    rpath = out_path.with_suffix(".report.json")
    rpath.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"完成 {report['elapsed_seconds']}s → {out_path}")
    return report


def _place(vocal, offset_seconds, total_samples, sr):
    """把人声按 offset 放到时间线上。offset>0 延后，<0 提前（切掉开头）。"""
    shift = int(round(offset_seconds * sr))
    out = np.zeros(total_samples, dtype=np.float32)
    if shift >= 0:
        src = vocal[: max(0, total_samples - shift)]
        out[shift: shift + len(src)] = src
    else:
        s = min(-shift, len(vocal))
        src = vocal[s:]
        out[: min(len(src), total_samples)] = src[:total_samples]
    return out
