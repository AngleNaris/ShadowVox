"""Batch isolation, desktop CLI parameters and GitHub update responses."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from shadowvox import __version__, cli, jobs, mixing, pipeline, updates


class JobTests(unittest.TestCase):
    def test_batch_continues_and_applies_per_item_preprocessing(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            song = folder/'song.wav'
            song.touch()
            dry = [folder/f'dry{i}.wav' for i in range(3)]
            dry[0].touch()
            dry[2].touch()
            items = [dict(dry=p, song=song, dry_has_backing=i == 2) for i, p in enumerate(dry)]
            items[2].update(alignment_language='ko', lyrics_path=folder/'reference.lrc')
            statuses = []
            with patch.object(jobs, 'export_job', return_value={'path': 'mixed.wav', 'html': 'report.html'}) as export:
                results = jobs.run_batch(items, folder, jobs.DEFAULT_PARAMS, update=statuses.append)
                self.assertEqual([c.args[3].dry_has_backing for c in export.call_args_list], [False, True])
                self.assertEqual([c.args[3].alignment_language for c in export.call_args_list], ['auto', 'ko'])
                self.assertEqual(export.call_args.kwargs['lyrics_path'], folder/'reference.lrc')
                self.assertTrue(all(c.args[3].fixed_master for c in export.call_args_list))
            self.assertEqual([r['state'] for r in results], ['done', 'error', 'done'])
            self.assertEqual([r['state'] for r in statuses], ['running', 'done', 'running', 'error', 'running', 'done'])

    def test_stop_does_not_start_following_items(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory)/'input.wav'
            audio.touch()
            states = []
            with patch.object(jobs, 'export_job', side_effect=lambda *args, log, **kw: log('下一阶段')) as export:
                results = jobs.run_batch([dict(dry=audio, song=audio)]*2, directory, jobs.DEFAULT_PARAMS,
                                         update=states.append, cancelled=lambda: bool(states))
            self.assertEqual(results, [dict(index=0, state='cancelled')])
            self.assertEqual(export.call_count, 1)

    def test_new_reference_cache_keeps_first_run_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            song = folder/'song.wav'
            song.touch()
            vocal = np.linspace(-.1, .1, 200, dtype=np.float32)
            accompaniment = np.stack((vocal*12, vocal*13))
            stems = dict(vocals=vocal, instrumental=accompaniment)
            with patch.object(pipeline, 'separate_song', return_value=stems) as separate, \
                 patch.object(pipeline, '_stems_ok', return_value=True):
                first = pipeline._load_or_separate(song, folder, None, True, lambda _: None)
                cached = pipeline._load_or_separate(song, folder, None, True, lambda _: None)
            self.assertEqual(separate.call_count, 1)
            for a, b in zip(first, cached):
                np.testing.assert_array_equal(a, b)

    def test_cli_manifest_and_desktop_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory)/'items.json'
            manifest.write_text(json.dumps([
                dict(dry='vocal.wav', song='reference.wav', dry_has_backing=True,
                     alignment_language='ja', lyrics_path='song.lrc'),
                dict(dry='vocal2.wav', reference_vocal='original-vocal.wav', instrumental='backing.wav'),
            ]), encoding='utf-8')
            with patch.object(jobs, 'run_batch', return_value=[]) as batch:
                self.assertEqual(cli.main(['batch', '--manifest', str(manifest), '-o', directory,
                                           '--ratio', '-8', '--mixdown', '65', '--no-post', '--alignment-language', 'auto']), 0)
            items, output, params = batch.call_args.args
            self.assertEqual(items[0]['dry'], str(manifest.parent/'vocal.wav'))
            self.assertTrue(items[0]['dry_has_backing'])
            self.assertEqual(items[0]['alignment_language'], 'ja')
            self.assertEqual(items[0]['lyrics_path'], str(manifest.parent/'song.lrc'))
            self.assertEqual(params['alignment_language'], 'auto')
            self.assertEqual(items[1]['reference_vocal'], str(manifest.parent/'original-vocal.wav'))
            self.assertEqual(items[1]['instrumental'], str(manifest.parent/'backing.wav'))
            self.assertEqual(output, manifest.parent)
            self.assertEqual((params['ratio'], params['mixdown'], params['mix_effects']), (-8, 65, False))

    def test_cli_requires_a_complete_and_exclusive_reference(self):
        for args in (['dry.wav', '--reference-vocal', 'vocal.wav'],
                     ['desktop', 'dry.wav', 'song.wav', '--reference-vocal', 'vocal.wav',
                      '--instrumental', 'bed.wav', '-o', 'out'],
                     ['batch', 'dry.wav', '--instrumental', 'bed.wav', '-o', 'out']):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main(args)
            self.assertEqual(error.exception.code, 2)

    def test_desktop_cli_accepts_optional_lrc_with_reference_stems(self):
        with patch.object(jobs, 'run_batch', return_value=[]) as batch:
            code = cli.main(['desktop', 'dry.wav', '--reference-vocal', 'vocal.wav',
                             '--instrumental', 'bed.wav', '--lyrics', 'song.lrc', '-o', 'out'])
        items, _, params = batch.call_args.args
        self.assertEqual(code, 0)
        self.assertEqual(items, [dict(dry='dry.wav', reference_vocal='vocal.wav', instrumental='bed.wav')])
        self.assertEqual(params['lyrics_path'], Path('song.lrc'))

    def test_genre_preserves_the_job_language(self):
        chosen = jobs.options_from(dict(jobs.DEFAULT_PARAMS, genre_preset='说唱', alignment_language='en'))
        self.assertEqual(chosen.alignment_language, 'en')
        self.assertEqual(chosen.full_alignment_backend, 'multilingual')
        self.assertEqual(jobs.options_from(jobs.DEFAULT_PARAMS).alignment_language, 'auto')
        self.assertEqual(jobs.options_from(jobs.DEFAULT_PARAMS).full_alignment_backend, 'multilingual')
        self.assertEqual(jobs.options_from(dict(jobs.DEFAULT_PARAMS, alignment_language='zh')).full_alignment_backend, 'hubertfa_zh')

    def test_fine_controls_resolve_the_actual_macro_values_and_override_independently(self):
        params = dict(jobs.DEFAULT_PARAMS, correction=80, beauty=30, fusion=70, rhythm=False)
        before = jobs.options_from(params)
        controls = jobs.sound_parameters(params)
        self.assertEqual(len(controls), 16)
        self.assertEqual((controls['strength'], controls['rhythm_strength']), (90., 0.))
        self.assertEqual(controls['large_note_limit_cents'], 300.)
        original = dict(params, fine_tuning=controls)
        restored = jobs.options_from(original)
        self.assertAlmostEqual(restored.mix_harmonics, before.mix_harmonics)
        self.assertAlmostEqual(restored.rhythm_max_rate, before.rhythm_max_rate)
        params['fine_tuning'] = dict(rhythm_strength=45, denoise_strength=0, mix_delay=40,
                                     large_note_limit_cents=235, vocal_gain_db=-1.5)
        tuned = jobs.options_from(params)
        self.assertTrue(tuned.rhythm and not tuned.denoise)
        self.assertEqual((tuned.rhythm_strength, tuned.denoise_strength, tuned.mix_delay), (.45, 0., .4))
        self.assertEqual((tuned.large_note_limit_cents, tuned.vocal_gain_db), (235., -1.5))
        self.assertEqual((tuned.mix_reverb, tuned.register_detail), (before.mix_reverb, before.register_detail))

    def test_linked_view_reads_fine_edits_without_changing_other_effects(self):
        params = dict(jobs.DEFAULT_PARAMS, correction=70, beauty=60, fusion=40, ratio=15)
        before = jobs.sound_control_values(params)
        self.assertEqual(before['basic'], {})
        self.assertEqual((before['fine']['strength'], before['fine']['mix_eq']), (85, 120))
        params['fine_tuning'] = dict(rhythm_strength=80, mix_eq=84, mix_delay=70, vocal_gain_db=-.9,
                                     max_shift_cents=275)
        result = jobs.sound_control_values(params)
        self.assertEqual(result['basic'], dict(correction=40, beauty=42, fusion=35, ratio=-15))
        self.assertEqual(result['fine']['max_shift_cents'], 275)
        self.assertEqual(result['fine']['mix_reverb'], before['fine']['mix_reverb'])
        self.assertEqual(params['correction'], 70)

    def test_captured_processed_vocal_is_the_wet_vocal_in_the_mix(self):
        sr = 44100
        t = np.arange(sr, dtype=np.float32)/sr
        vocal = (.15*np.sin(2*np.pi*220*t) * (t < .5)).astype(np.float32)
        bed = (.02*np.sin(2*np.pi*330*t) * np.ones((2, 1))).astype(np.float32)
        capture = {}
        mixed, _ = mixing.enhance(vocal, bed, sr, duck=0, capture=capture, capture_vocal_mix=True)
        wet_vocal = capture['vocal_mix']
        np.testing.assert_array_equal(mixed, bed + wet_vocal)
        self.assertTrue(np.any(wet_vocal[:, sr//2:] != 0))
        self.assertTrue(np.any(wet_vocal[0] != wet_vocal[1]))

    def test_custom_vocal_eq_shapes_low_end_relaxes_lowcut_and_reports(self):
        from shadowvox.reporting import parameter_rows

        opts = jobs.options_from(dict(jobs.DEFAULT_PARAMS, vocal_eq={'low': 3.5, 'low_mid': 1.5, 'air': -1.0}))
        self.assertEqual(opts.vocal_eq, {'low': 3.5, 'low_mid': 1.5, 'mid': 0.0, 'presence': 0.0, 'air': -1.0})
        genre_opts = jobs.options_from(dict(jobs.DEFAULT_PARAMS, genre_preset='摇滚', vocal_eq={'low': 3.0}))
        self.assertEqual(genre_opts.vocal_eq['low'], 3.0)
        self.assertIsNone(jobs.options_from(dict(jobs.DEFAULT_PARAMS, vocal_eq={'low': 0.0})).vocal_eq)

        sr = 44100
        t = np.arange(sr, dtype=np.float32) / sr
        vocal = (0.12 * np.sin(2 * np.pi * 140 * t) + 0.12 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)
        bed = np.zeros((2, sr), dtype=np.float32)
        _, base_stats = mixing.enhance(vocal, bed, sr, lowcut_hz=80.0, eq=1.0, duck=0., reverb=0., delay_amount=0.,
                                       profile={'adaptive_eq': True})
        boosted, eq_stats = mixing.enhance(vocal, bed, sr, lowcut_hz=80.0, eq=1.0, duck=0., reverb=0., delay_amount=0.,
                                           profile={'adaptive_eq': True}, vocal_eq={'low': 4.0, 'air': -2.0})
        flat, _ = mixing.enhance(vocal, bed, sr, lowcut_hz=80.0, eq=1.0, duck=0., reverb=0., delay_amount=0.,
                                 profile={'adaptive_eq': True})
        # 提升低频时自动放宽低切并显著增强 140Hz 相对 3kHz 的能量比
        self.assertLess(eq_stats['effective_lowcut_hz'], base_stats['effective_lowcut_hz'])
        self.assertEqual(eq_stats['user_vocal_eq']['low'], 4.0)
        freqs = np.fft.rfftfreq(sr, 1.0 / sr)
        spec_flat = np.abs(np.fft.rfft(flat[0]))
        spec_boost = np.abs(np.fft.rfft(boosted[0]))
        ratio_flat = spec_flat[np.argmin(np.abs(freqs - 140))] / max(spec_flat[np.argmin(np.abs(freqs - 3000))], 1e-9)
        ratio_boost = spec_boost[np.argmin(np.abs(freqs - 140))] / max(spec_boost[np.argmin(np.abs(freqs - 3000))], 1e-9)
        self.assertGreater(ratio_boost, ratio_flat * 1.25)

        rows = dict(parameter_rows({'options': {'vocal_eq': opts.vocal_eq, 'mix_effects': True}}))
        self.assertIn('人声 EQ', rows)
        self.assertIn('低频 +3.5 dB', rows['人声 EQ'])


class UpdateTests(unittest.TestCase):
    def check_release(self, data):
        with patch.object(updates, 'urlopen', return_value=io.BytesIO(json.dumps(data).encode())) as request:
            result = updates.check_update()
            self.assertTrue(request.call_args.args[0].full_url.endswith('/AngleNaris/ShadowVox/releases/latest'))
        return result

    def test_numeric_version_comparison_and_trusted_release_link(self):
        with patch.object(updates, '__version__', '9.5.0'):
            result = self.check_release({'tag_name': 'v9.10.0', 'html_url': 'https://example.org'})
            self.assertEqual(result['state'], 'newer')
            self.assertEqual(result['url'], 'https://github.com/AngleNaris/ShadowVox/releases/tag/v9.10.0')
            self.assertEqual(self.check_release({'tag_name': 'v9.4.9'})['state'], 'ahead')
        self.assertEqual(self.check_release({'tag_name': 'v'+__version__})['state'], 'current')
        self.assertEqual(self.check_release({'tag_name': 'v99.0.0', 'prerelease': True})['state'], 'error')

    def test_unavailable_rate_limit_and_offline(self):
        cases = [(HTTPError('', 404, '', {}, None), 'unavailable'),
                 (HTTPError('', 403, '', {'X-RateLimit-Remaining': '0'}, None), 'limited'),
                 (URLError('offline'), 'error')]
        for error, expected in cases:
            with self.subTest(expected=expected), patch.object(updates, 'urlopen', side_effect=error):
                self.assertEqual(updates.check_update()['state'], expected)
