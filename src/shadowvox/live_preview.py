"""复用已分析素材，后台重算播放位置附近的草稿。"""
from pathlib import Path

import numpy as np

from . import audio, config as C
from .pipeline import render_waveform


def _repair_key(declip, effects):
    effect = (effects or {}).get('declip')
    return (effect['path'], tuple(effect['revision'])) if effect else declip


class PreviewCache:
    def __init__(self, capture, report):
        self.data = capture
        self.report = report
        self.initial = capture['options']
        self.initial_repair = _repair_key(self.initial['declip'], self.initial.get('vst_effects'))
        self.fixed = capture['dry_before_denoise'] if self.initial_repair else None
        self.fixed_key = self.initial_repair
        self.cleaned = {}
        if 'denoised_dry' in capture:
            self.cleaned[self.initial_repair] = capture['denoised_dry']
        self.cleaned_chunks = {}
        self.extractor = None
        self.full_shift = None
        self.shift_detail = None

    def repaired_source(self, opts, key, checkpoint):
        from .repair import prepare_vocal

        raw = self.data['dry_input']
        if not key:
            return raw
        if self.fixed is None or self.fixed_key != key:
            effect = (opts.vst_effects or {}).get('declip')
            self.fixed, _ = prepare_vocal(raw, C.VOC_SR, opts.declip, effect, checkpoint=checkpoint)
            self.cleaned.pop(self.fixed_key, None)
            self.cleaned_chunks.clear()
            self.fixed_key = key
        return self.fixed

    def source(self, opts, segment=None, *, checkpoint=None):
        repair_key = _repair_key(opts.declip, opts.vst_effects)
        source = self.repaired_source(opts, repair_key, checkpoint)
        if not opts.denoise or not opts.denoise_strength:
            return source
        if repair_key not in self.cleaned:
            from .denoise import process
            if segment is None:
                self.cleaned[repair_key] = process(source, C.VOC_SR)
            else:
                a = max(0, int(segment[0] - C.VOC_SR))
                b = min(len(source), int(segment[1] + C.VOC_SR))
                if b <= a:
                    return source
                key = (repair_key, a, b)
                if key not in self.cleaned_chunks:
                    self.cleaned_chunks.clear()
                    self.cleaned_chunks[key] = process(source[a:b], C.VOC_SR)
                local = source.copy()
                local[a:b] += (self.cleaned_chunks[key] - source[a:b]) * opts.denoise_strength
                return local
        clean = self.cleaned[repair_key]
        if opts.denoise_strength == 1:
            return clean
        return source + (clean - source) * opts.denoise_strength

    def plan(self, opts, source):
        from .full_align import align, plan_segments
        strength = opts.rhythm_strength if opts.rhythm else 0.
        plan = self.data.get('rhythm_plan')
        if plan is None:
            hint = 0.
            backend = opts.full_alignment_backend
            if backend == 'hubertfa_zh' or (backend == 'multilingual' and opts.alignment_language == 'auto'):
                from .rhythm import wide_onset_offset
                hint = -wide_onset_offset(self.data['input_f0'], self.data['ref_f0'])
            align(source, self.data['reference_original'], C.VOC_SR, log=lambda _: None,
                  strength=0., capture=self.data, max_rate=opts.rhythm_max_rate,
                  backend=backend, offset_hint=hint, lyrics=self.data.get('lyrics', ()),
                  dry_f0=self.data.get('input_f0'), ref_f0=self.data.get('ref_f0'), language=opts.alignment_language)
            plan = self.data['rhythm_plan']
        if plan.get('backend') == 'hubertfa_zh':
            from .hubert_alignment import plan_segments as chinese_plan
            pieces, stats = chinese_plan(plan, strength, opts.rhythm_max_rate)
            return pieces, stats, 0.
        pieces, stats = plan_segments(plan['dry_t'], plan['ref_t'], plan['dry_seconds'],
            plan['ref_seconds'], plan['voiced'], anchors=plan['anchors'], offset=plan['offset'],
            acoustic_trusted=plan['acoustic_trusted'], strength=strength,
            max_rate=opts.rhythm_max_rate, keep_position_at_zero=plan.get('keep_position_at_zero', False))
        return pieces, stats, plan['offset']

    @staticmethod
    def _placed(source, start, end, move):
        sr = C.VOC_SR
        count = max(0, end - start)
        out = np.zeros(count, dtype=np.float32)
        shift = round(move * sr)
        src_start = max(0, start - shift)
        src_end = min(len(source), end - shift)
        if src_end > src_start:
            dest = src_start + shift - start
            out[dest:dest + src_end - src_start] = source[src_start:src_end]
        return out

    @staticmethod
    def _warped(source, pieces, start, end, *, checkpoint=None):
        from .full_align import render_segments
        return render_segments(source, pieces, C.VOC_SR, start=start, end=end, checkpoint=checkpoint)

    def _pitch(self, vocal, reference, opts, protected, start, mapping, *, renderer, checkpoint=None):
        if not opts.strength:
            return vocal
        from .f0 import FcpeExtractor
        from .align import estimate_shift
        if self.extractor is None:
            self.extractor = FcpeExtractor()
        dry_f0 = self.extractor.extract(vocal, C.VOC_SR)
        ref_f0 = self.extractor.extract(reference, C.VOC_SR)
        pitch_reference = {}
        if mapping is not None:
            from .full_align import pitch_mapping
            times, valid = pitch_mapping(*mapping, len(dry_f0), C.F0_FRAME_RATE, start/C.VOC_SR)
            rel_times = times - start / C.VOC_SR
            plan = mapping[1]
            plan_backend = plan.get('backend', opts.full_alignment_backend)
            if plan_backend != 'multilingual' or (opts.rhythm and opts.rhythm_strength > 0 and plan.get('anchors')):
                from .align import augment_pitch_correspondence
                rel_times, valid, _ = augment_pitch_correspondence(
                    dry_f0, ref_f0, rel_times, valid, fps=C.F0_FRAME_RATE)
            pitch_reference = dict(reference_times=rel_times, reference_valid=valid)
            protected = []
        shift = estimate_shift(dry_f0, ref_f0, strength=opts.strength,
                               max_shift_cents=opts.max_shift_cents, offset_override=0., pitch_mode='register',
                               register_detail=opts.register_detail,
                               large_note_limit_cents=opts.large_note_limit_cents,
                               **pitch_reference).shift_cents
        for lo, hi in protected:
            a = max(0, round((lo-start/C.VOC_SR) * C.F0_FRAME_RATE))
            b = max(0, round((hi-start/C.VOC_SR) * C.F0_FRAME_RATE))
            shift[a:b] = 0
        if renderer == 'signalsmith':
            from .signalsmith import smooth_render_shift
            shift = smooth_render_shift(shift, f0=dry_f0)
        return render_waveform(vocal, C.VOC_SR, shift, renderer,
                               f0=dry_f0, checkpoint=checkpoint)

    def render(self, opts, position, seconds=12, *, checkpoint=None):
        """返回窗口起点与立体声草稿，允许调用方在处理阶段之间取消。"""
        check = checkpoint if checkpoint is not None else lambda: None
        from .mixing import enhance, bus_compress, master
        sr = C.VOC_SR
        total = self.data['inst'].shape[1]
        start = max(0, min(total-1, round((position-2) * sr)))
        end = min(total, max(start + 1, round((position + seconds) * sr)))
        local_reference = None
        reference_shift = self.report.get('rhythm', {}).get('reference_shift_seconds',0.)
        gate = self.data.get('gap_keep_intervals')
        repair_key = _repair_key(opts.declip, opts.vst_effects)
        if (effect := (opts.vst_effects or {}).get('declip')) and not Path(effect['path']).exists():
            from .vst_host import EffectError, effect_error_label

            raise EffectError(f'{effect_error_label("declip", effect)}：插件文件不存在')
        same_source = repair_key == self.initial_repair and all(getattr(opts, key) == self.initial[key] for key in
                          ('denoise', 'denoise_strength', 'rhythm', 'rhythm_strength', 'rhythm_max_rate'))
        if opts.needs_pitch_mapping and not self.data.get('pitch_reference'):
            same_source = False
        detail = (opts.register_detail, opts.max_shift_cents, opts.large_note_limit_cents)
        original_detail = (self.initial.get('register_detail',0.),self.initial.get('max_shift_cents',450.),
                           self.initial.get('large_note_limit_cents',None))
        renderer = 'psola' if opts.renderer == 'vocoder' else opts.renderer
        reused_vocal = (same_source and opts.strength == self.initial['strength'] and detail == original_detail
                        and opts.renderer == self.initial['renderer']
                        and opts.mute_reference_gaps == self.initial.get('mute_reference_gaps',False))
        if reused_vocal:
            vocal = self.data['vocal'][start:end].copy()
            vocal *= 10 ** ((opts.vocal_gain_db - self.initial['vocal_gain_db']) / 20)
            accompaniment = self.data['inst'][:, start:end].copy()
        elif same_source:
            from .align import estimate_shift
            if self.full_shift is None or self.shift_detail != detail:
                initial_strength = self.initial['strength']
                if initial_strength and detail == original_detail:
                    self.full_shift = self.data['shift_cents'] / initial_strength
                else:
                    pitch_reference = self.data.get('pitch_reference', {})
                    self.full_shift = estimate_shift(self.data['dry_f0'], self.data['ref_f0'],
                        strength=1., max_shift_cents=opts.max_shift_cents, offset_override=-self.data['move'],
                        pitch_mode='register', register_detail=opts.register_detail,
                        large_note_limit_cents=opts.large_note_limit_cents, **pitch_reference).shift_cents
                    protected = [] if pitch_reference else self.report.get('rhythm', {}).get('protected_intervals_seconds', [])
                    for lo, hi in protected:
                        self.full_shift[round(lo*C.F0_FRAME_RATE):round(hi*C.F0_FRAME_RATE)] = 0
                self.shift_detail = detail
            move = self.data['move']
            vocal = self._placed(self.data['aligned_dry'], start, end, move)
            times = (start / sr - move) + np.arange(int(np.ceil(len(vocal) / sr * C.F0_FRAME_RATE))) / C.F0_FRAME_RATE
            shift = np.interp(times * C.F0_FRAME_RATE, np.arange(len(self.full_shift)),
                              self.full_shift, left=0., right=0.) * opts.strength
            if opts.strength:
                dry_f0_track = self.data.get('dry_f0')
                local_f0 = (np.interp(times * C.F0_FRAME_RATE, np.arange(len(dry_f0_track)),
                                      dry_f0_track, left=0., right=0.)
                            if dry_f0_track is not None else self.data.get('input_f0'))
                if renderer == 'signalsmith':
                    from .signalsmith import smooth_render_shift
                    shift = smooth_render_shift(shift, f0=local_f0)
                vocal = render_waveform(vocal, sr, shift, renderer, f0=local_f0,
                                        checkpoint=checkpoint)
            vocal *= self.data['vocal_normalization'] * 10 ** (opts.vocal_gain_db / 20)
            accompaniment = self.data['inst'][:, start:end].copy()
        else:
            mapping = None
            stats = {}
            if (opts.rhythm and opts.rhythm_strength) or opts.needs_pitch_mapping:
                raw = self.repaired_source(opts, repair_key, checkpoint)
                pieces, stats, _ = self.plan(opts, raw)
                check()
                reference_shift = stats['reference_shift_seconds']
                bounds = []
                for piece in pieces:
                    lo, hi = max(start/sr, piece['target'][0]), min(end/sr, piece['target'][-1])
                    if hi > lo:
                        bounds.extend(np.interp([lo, hi], piece['target'], piece['source']))
                segment = (min(bounds)*sr, max(bounds)*sr) if bounds else (0, 0)
                source = self.source(opts, segment=segment, checkpoint=checkpoint)
                check()
                vocal, protected = self._warped(source, pieces, start, end, checkpoint=checkpoint)
                mapping = (pieces, self.data['rhythm_plan'])
            else:
                move = 0.
                reference_shift = 0.
                source = self.source(opts, segment=(start-move*sr, end-move*sr), checkpoint=checkpoint)
                check()
                vocal = self._placed(source, start, end, move)
                protected = []
            reference = self._placed(self.data['reference_original'], start, end, reference_shift)
            local_reference = reference
            original_bed = self.data['inst_original']
            accompaniment = np.vstack([self._placed(ch, start, end, reference_shift) for ch in original_bed])
            vocal = self._pitch(vocal, reference, opts, protected, start, mapping,
                                renderer=renderer, checkpoint=checkpoint)
            vocal *= self.data['vocal_normalization'] * 10 ** (opts.vocal_gain_db / 20)
            if opts.mute_reference_gaps:
                from .vocal_gate import keep_intervals
                plan_backend = mapping[1].get('backend', opts.full_alignment_backend) if mapping else opts.full_alignment_backend
                preserve = (protected if plan_backend == 'multilingual'
                            else stats.get('vocal_preserve_intervals_seconds', ()))
                gate, _ = keep_intervals(self.data['reference_singing'], self.data.get('source_singing', ()), sr,
                    pieces=mapping[0] if mapping else None, reference_shift=reference_shift,
                    protected=preserve)
        check()
        if opts.mute_reference_gaps and not reused_vocal:
            from .vocal_gate import mute_gaps
            if gate is None:
                front = round(reference_shift*sr)
                gate = [(a+front,b+front) for a,b in self.data['reference_singing']]
            vocal, _ = mute_gaps(vocal,gate,sr,start)
        # 较短尾段补零，保证滤波器与包络计算有足够输入。
        length = len(vocal)
        if length < sr // 2:
            pad = sr // 2 - length
            vocal = np.pad(vocal, (0, pad))
            accompaniment = np.pad(accompaniment, ((0, 0), (0, pad)))
        baseline = self.report.get('mixing', {})
        if opts.mix_effects:
            curve = self.data.get('mix_gain_curve')
            gain_db = (np.interp((start + np.arange(len(vocal))) / sr,
                                curve['times'], curve['gain_db']) if curve is not None else None)
            reference = None
            if curve is None:
                if local_reference is not None:
                    reference = np.pad(local_reference, (0, max(0, len(vocal)-len(local_reference))))
                elif self.data.get('reference') is not None:
                    reference = self._placed(self.data['reference'], start, start+len(vocal), 0.)
            mixed, _ = enhance(vocal, accompaniment, sr, space=opts.mix_space,
                lowcut_hz=opts.mix_lowcut_hz, eq=opts.mix_eq, compression=opts.mix_compression,
                deessing=opts.mix_deess, harmonics=opts.mix_harmonics, reverb=opts.mix_reverb, delay_amount=opts.mix_delay,
                duck=opts.mix_duck, reference_vocal=reference,
                vocal_gain_db=opts.vocal_gain_db, gain_db=gain_db, profile=opts.mix_profile,
                vocal_diagnosis=self.data.get('vocal_diagnosis'), vst_effects=opts.vst_effects,
                checkpoint=checkpoint, vocal_eq=opts.vocal_eq)
            check()
            if opts.fixed_master:
                if opts.master_density and baseline.get('input_lufs') is not None:
                    from .density import densify
                    mixed, _ = densify(mixed, sr, baseline['input_lufs'], opts.master_density,
                                       baseline.get('density'), checkpoint=checkpoint)
            elif opts.master_density is not None:
                mixed, _ = master(mixed,sr,opts.target_lufs,opts.true_peak_ceiling,
                                  density=opts.master_density,density_reference=baseline.get('density'))
            else:
                gain = baseline.get('master_gain_db', 0.) + opts.target_lufs - baseline.get('target_lufs', -16.)
                if baseline.get('bus_compression', {}).get('enabled'):
                    bus_gain = baseline.get('bus_normalization_db', 0.)
                    mixed, _ = bus_compress(mixed * 10**(bus_gain / 20), sr)
                    gain -= bus_gain
                gain += baseline.get('true_peak_correction_db', 0.)
                mixed *= 10 ** (gain / 20)
        else:
            mixed = accompaniment + vocal[None, :]
        if opts.fixed_master:
            # 草稿用整曲的母带增益并叠加目标响度差近似，避免每次编辑重新迭代整曲响度。
            base_target = baseline.get('target_lufs', opts.target_lufs)
            lufs_delta = (opts.target_lufs - base_target) if base_target is not None else 0.
            mixed *= 10**((baseline.get('master_gain_db', 0.)+baseline.get('true_peak_correction_db', 0.)+lufs_delta)/20.)
        peak = audio.peak(mixed)
        ceiling = 10 ** (opts.true_peak_ceiling / 20)
        if peak > ceiling:
            mixed *= ceiling / peak
        return start, np.ascontiguousarray(mixed[:, :length].T, dtype=np.float32)
