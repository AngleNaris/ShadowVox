"""WebView 工作台验收：真实 Qt 键鼠事件、布局宽度、预设、整曲处理、版本保存、草稿与报告。

需要可显示的桌面会话（QtWebEngine 不支持 offscreen）。证据截图写到 out/desktop_preview/shadowvox_ui。
"""
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import os
os.environ['SHADOWVOX_WINDOW'] = '980x740'
from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, QSettings, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import numpy as np
import soundfile as sf

from shadowvox.gui import StudioWindow
from shadowvox.gui_bridge import Bridge
from shadowvox import __version__, config as C

OUT = ROOT/'out/releases'/__version__/'workflow'


def contrast_checks():
    css = (ROOT/'src/shadowvox/ui/style.css').read_text(encoding='utf-8')
    root = css.split(':root {', 1)[1].split('}', 1)[0]
    tokens = dict(re.findall(r'--([a-z-]+):\s*(#[0-9a-f]{6})', root))
    def lum(value):
        rgb = [int(value[i:i+2], 16)/255 for i in (1, 3, 5)]
        rgb = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in rgb]
        return sum(a*b for a, b in zip(rgb, (.2126, .7152, .0722)))
    result = {}
    for fg, bg, minimum in [('text', 'base', 4.5), ('muted', 'base', 4.5), ('muted', 'surface', 4.5), ('ink', 'accent', 4.5),
                            ('ink', 'accent-down', 4.5), ('accent', 'field', 4.5), ('accent-down', 'focus', 4.5),
                            ('error', 'base', 4.5), ('border', 'surface', 3), ('text', 'focus', 4.5)]:
        lo, hi = sorted([lum(tokens[fg]), lum(tokens[bg])])
        ratio = (hi+.05)/(lo+.05)
        assert ratio >= minimum, (fg, bg, ratio)
        result[f'{fg}/{bg}'] = round(ratio, 2)
    return result


class Harness:
    def __init__(self):
        self.app = QApplication.instance() or QApplication([])
        self.window = StudioWindow(); self.window.show()
        loop = QEventLoop(); self.window.view.loadFinished.connect(lambda ok: loop.quit()); loop.exec()
        self.wait(800)
        self.target = self.window.view.focusProxy()

    def wait(self, ms):
        end = time.monotonic()+ms/1000
        while time.monotonic() < end:
            self.app.processEvents(); time.sleep(.005)

    def js(self, script):
        box, loop = [], QEventLoop()
        self.window.view.page().runJavaScript(script, 0, lambda r: (box.append(r), loop.quit()))
        QTimer.singleShot(5000, loop.quit); loop.exec()
        return box[0] if box else None

    def jsj(self, script):
        # 数组/对象结果经 JSON 传回（runJavaScript 不转换 JS 数组）
        return json.loads(self.js(f'JSON.stringify({script})'))

    def until(self, script, timeout=180):
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            if self.js(script): return True
            self.wait(200)
        raise TimeoutError(script)

    def center(self, selector):
        r = self.jsj(f"(() => {{ const r = document.querySelector({json.dumps(selector)}).getBoundingClientRect(); return [r.left + r.width/2, r.top + r.height/2]; }})()")
        zoom = self.window.view.zoomFactor()
        return QPoint(round(r[0] * zoom), round(r[1] * zoom))

    def reveal(self, selector, block='nearest'):
        self.js(f"document.querySelector({json.dumps(selector)}).scrollIntoView({{block:{json.dumps(block)}}}); 1")
        self.wait(100)

    def click(self, selector, button=Qt.LeftButton):
        self.reveal(selector)
        QTest.mouseClick(self.target, button, Qt.NoModifier, self.center(selector)); self.wait(120)

    def move(self, point, buttons=Qt.NoButton):
        local, global_pos = QPointF(point), QPointF(self.target.mapToGlobal(point))
        self.app.sendEvent(self.target, QMouseEvent(QEvent.MouseMove, local, global_pos, Qt.NoButton, buttons, Qt.NoModifier))
        self.wait(70)

    def dclick(self, point):
        # WebEngine 需要真实的 Press/Release/DblClick/Release 序列才识别为双击
        p, g = QPointF(point), QPointF(self.target.mapToGlobal(point))
        for kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease):
            buttons = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
            self.app.sendEvent(self.target, QMouseEvent(kind, p, g, Qt.LeftButton, buttons, Qt.NoModifier)); self.wait(20)
        self.wait(120)

    def key(self, key, modifier=Qt.NoModifier):
        QTest.keyClick(self.target, key, modifier); self.wait(80)

    def shot(self, name):
        self.wait(300); self.window.grab().save(str(OUT/(name+'.png')))


def check_gui():
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = {'contrast': contrast_checks()}
    h = Harness(); w = h.window
    h.js("localStorage.clear(); 1"); w.view.reload(); h.wait(1500); h.target = w.view.focusProxy()
    js = h.js
    assert js("document.querySelector('#dry-has-backing').disabled")

    h.click('#genre-button')
    h.until("$('#genre-menu').matches(':popover-open') && $('#genre-button').getAttribute('aria-expanded') === 'true'", 5)
    assert js("$$('#genre-list button .genre-summary').length === 8 && $('#genre-manual').disabled")
    h.key(Qt.Key_Down)
    assert js("document.activeElement === $$('#genre-list .menu-item')[2]")
    h.shot('genre-presets')
    h.key(Qt.Key_Escape)
    h.until("!$('#genre-menu').matches(':popover-open') && document.activeElement.id === 'genre-button'", 5)
    h.click('#genre-button'); h.click('[data-genre="说唱"]')
    assert js("params().genre_preset === '说唱' && $('#sound-correction').disabled && $('#sound-beauty').disabled && $('#sound-mixdown').disabled && !$('#genre-banner') && !$('#genre-panel').inert && $('#genre-panel').getAttribute('aria-hidden') === 'false'")
    h.click('#genre-button')
    h.until("$('#genre-menu').matches(':popover-open') && document.activeElement.dataset.genre === '说唱'", 5)
    assert js("getComputedStyle($('[data-genre=说唱] .genre-check')).visibility === 'visible'")
    h.shot('genre-selected')
    h.key(Qt.Key_Escape)
    h.shot('genre-locked')
    h.click('#btn-settings')
    assert js('!saveOptions().save_original_stems && !saveOptions().save_processed_vocal')
    h.click('[data-save-option=save_original_stems]')
    h.click('[data-save-option=save_processed_vocal]')
    h.shot('save-options')
    h.key(Qt.Key_Escape); h.wait(350)
    w.view.reload(); h.wait(1500); h.target = w.view.focusProxy()
    assert js("saveOptions().save_original_stems && saveOptions().save_processed_vocal && params().genre_preset === '说唱' && $('#sound-correction').disabled")
    h.click('#genre-unlock')
    assert js("params().genre_preset === '' && !$('#sound-correction').disabled && $('#genre-panel').inert && $('#genre-panel').getAttribute('aria-hidden') === 'true'")
    js("applyPreset({params:{}}); 1")

    # 双轴：键盘微调、悬停读数、斜拖同时调整、双击复位。
    field = '.xy-field[data-x=correction]'
    point = field + ' .xy-point'
    h.reveal(field, 'center')
    h.move(QPoint(4, 4))
    assert js("getComputedStyle(document.querySelector('.xy-tip')).visibility === 'hidden'")
    h.move(h.center(point))
    assert js("getComputedStyle(document.querySelector('.xy-tip')).visibility === 'visible'")
    h.js("document.querySelector('#sound-correction').focus(); 1")
    h.key(Qt.Key_Left); assert js('P.correction') == 49
    h.dclick(h.center(point)); assert js('P.correction') == 50
    start = h.center(point)
    distance = round(js("document.querySelector('.xy-scale').getBoundingClientRect().width") * .15)
    QTest.mousePress(h.target, Qt.LeftButton, Qt.NoModifier, start)
    for n in range(1, 5):
        shift = round(distance * n / 4)
        h.move(start + QPoint(shift, -shift), Qt.LeftButton)
    QTest.mouseRelease(h.target, Qt.LeftButton, Qt.NoModifier, start + QPoint(distance, -distance)); h.wait(100)
    assert all(64 <= value <= 66 for value in h.jsj('[P.correction, P.beauty]'))
    h.dclick(h.center(point))
    assert js("localStorage.getItem('sv_param_correction')") == '50'
    assert js('P.beauty') == 50
    h.reveal('#sound-mixdown')
    h.js("document.querySelector('#sound-mixdown').focus(); 1"); h.key(Qt.Key_Left)
    assert js('P.mixdown') == 99
    h.dclick(h.center('#sound-mixdown')); assert js('P.mixdown') == 100

    assert js("!$('#btn-batch') && !$('#batch-dialog') && !$('[data-switch=mix_effects]') && params().mix_effects")
    js("setSound({beauty: 60, fusion: 40}); showSoundView('fine'); 1")
    h.until("!$('#sound-fine').hidden && soundPosition('mix_eq') === 120 && soundPosition('mix_delay') === 80", 5)
    before = h.jsj('params()')
    assert before['fine_tuning'] == {}
    h.shot('fine-controls')
    js("setSound({mix_eq: 84, mix_delay: 70}); showSoundView('basic'); 1")
    h.until("!$('#sound-basic').hidden && soundPosition('beauty') === 42 && soundPosition('fusion') === 35", 5)
    assert h.jsj('params().fine_tuning') == {'mix_eq': 84, 'mix_delay': 70}
    h.click('.pad[data-slot="2"]')
    h.js("$('#sound-beauty').focus(); 1"); h.key(Qt.Key_Up)
    assert h.jsj('params().fine_tuning') == {'mix_delay': 70}
    h.click('[data-sound-view=fine]')
    h.until("!$('#sound-fine').hidden && soundPosition('mix_eq') === 86 && soundPosition('mix_delay') === 70", 5)
    h.click('.pad[data-slot="2"]')
    h.until("soundPosition('mix_eq') === 84 && soundPosition('mix_delay') === 70", 5)
    js("applyPreset({params:{}}); showSoundView('basic'); 1")
    h.until("!$('#sound-basic').hidden", 5)
    # 预设：左键空槽保存；改参数后左键应用；右键待确认，再右键删除
    h.click('.pad[data-slot="3"]'); assert js("JSON.parse(localStorage.getItem('sv_presets'))['3'].params.correction") == 50
    js("document.querySelector('#sound-beauty').focus(); 1"); h.key(Qt.Key_Up); assert js('P.beauty') == 51
    h.click('.pad[data-slot="3"]'); assert js('P.beauty') == 50
    js("presets[9] = {params:{strength:62,target_lufs:-21},switches:{denoise:false,mix_effects:true}}; renderPresets(); 1")
    h.click('.pad[data-slot="9"]')
    assert js("params().strength === 62 && params().denoise === false && hasLegacy('correction')")
    js("document.querySelector('#sound-correction').focus(); 1")
    h.key(Qt.Key_Right)
    assert js("!('strength' in params()) && !('target_lufs' in params())")
    h.click('.pad[data-slot="3"]')
    assert js("!('target_lufs' in params()) && P.correction === 50")
    h.click('.pad[data-slot="3"]', Qt.RightButton); assert js("document.querySelector('.pad[data-slot=\"3\"]').dataset.armed") == 'true'
    h.shot('preset-armed')
    h.click('.pad[data-slot="3"]', Qt.RightButton); assert js("!JSON.parse(localStorage.getItem('sv_presets'))['3']")

    # 缺项：点击主按钮时，缺少的输入闪红框且不开始处理
    h.click('#go'); assert js("document.querySelector('#in-song').classList.contains('need') && !run.busy")

    # 布局：各宽度无横向溢出；两个输入框等宽同行
    layout = {}
    for width, height in ((720, 600), (840, 700), (980, 740), (1080, 780)):
        w.resize(width, height); h.wait(400)
        h.js("document.querySelector('#content').scrollTop = 0; 1")
        m = h.jsj("""(() => { const c = document.querySelector('#content'), a = document.querySelector('.song-input').getBoundingClientRect(),
            b = document.querySelector('.dry-input').getBoundingClientRect();
            return { overflow: c.scrollWidth - c.clientWidth, chipDw: Math.abs(a.width - b.width), chipDy: Math.abs(a.top - b.top),
            switchFits: document.querySelector('#live-preview').getBoundingClientRect().right <
              document.querySelector('#p-meter').getBoundingClientRect().left,
            racks: [...document.querySelectorAll('.rack')].map(r => Math.round(r.getBoundingClientRect().width)) }; })()""")
        assert m['overflow'] <= 0 and m['chipDw'] <= 1 and m['chipDy'] <= 1 and m['switchFits'], (width, m)
        layout[width] = m; h.shot(f'empty-{width}')
        if width == 720:
            h.click('#genre-button')
            assert js("(() => { const r = $('#genre-menu').getBoundingClientRect(); return r.left >= 0 && r.right <= innerWidth && r.bottom <= innerHeight; })()")
            h.shot('genre-presets-720'); h.key(Qt.Key_Escape)
    evidence['layout'] = layout
    w.resize(980, 740); h.wait(300)

    # 整曲处理：自动保存 V1，报告与播放器就绪
    folder = Path(tempfile.mkdtemp(prefix='shadowvox-gui-', dir=OUT))
    selftest = ROOT/'tools/_selftest'
    # 拖放：音频落在原曲 / 干音框，文件夹落在输出目录（路径由 Qt 层取得后按落点分配）
    for selector, path in (('#in-song', selftest/'song.wav'), ('#in-dry', selftest/'dry.wav'), ('#out-card', folder)):
        c = h.center(selector)
        w.bridge.filesDropped.emit(json.dumps(dict(paths=[str(path)], x=c.x(), y=c.y()), ensure_ascii=False))
    h.until("inputs.song && inputs.dry && localStorage.getItem('sv_output')", 10)
    assert js("document.querySelector('#in-dry .mq').textContent") == 'dry.wav'
    assert Path(json.loads(js("localStorage.getItem('sv_output')"))) == folder
    lyrics = folder/'时间轴对应不同歌曲的原唱歌词.lrc'
    lyrics.write_text('[03:12.00]其他歌曲的一句', encoding='utf-8')
    selected = 'inputs.lyrics && !$("#clear-lyrics").hidden'
    with patch('shadowvox.gui_bridge.QFileDialog.getOpenFileName', return_value=(str(lyrics), '')) as picker:
        h.click('#in-lyrics'); h.until(selected, 5)
        assert '*.lrc' in picker.call_args.args[-1]
    h.click('#clear-lyrics'); h.until('!inputs.lyrics && $("#clear-lyrics").hidden', 5)
    assert not w.bridge.inputs['lyrics']
    alternate_song = folder/'alternate-song.wav'
    alternate_song.write_bytes((selftest/'song.wav').read_bytes())
    for selector, path in (('#in-lyrics', lyrics), ('#in-song', alternate_song),
                           ('#in-song', selftest/'song.wav'), ('#in-lyrics', lyrics)):
        pos = h.center(selector)
        w.bridge.filesDropped.emit(json.dumps(dict(paths=[str(path)], x=pos.x(), y=pos.y())))
        h.until(selected if selector == '#in-lyrics' else f'!inputs.lyrics && inputs.song.endsWith({json.dumps(path.name)})', 5)
    w.resize(720, 600); h.wait(350); h.shot('lyrics-selected-720'); w.resize(980, 740); h.wait(350)
    assert js("!document.querySelector('#dry-has-backing').disabled && !params().dry_has_backing")
    js("document.querySelector('#dry-has-backing').focus(); 1"); h.key(Qt.Key_Space)
    assert js('params().dry_has_backing')
    h.key(Qt.Key_Space); assert js('!params().dry_has_backing')
    started = time.monotonic(); h.click('#go')
    h.until('run.busy', 10); h.wait(2500); h.shot('processing')
    assert js("document.querySelector('#racks').inert && document.querySelector('#go').classList.contains('running')")
    assert js("document.querySelector('.dry-option').inert")
    h.until('state.ready && !run.busy && !run.settling')
    evidence['first_run_seconds'] = round(time.monotonic()-started, 1)
    assert (folder/'dry_V1.wav').is_file() and (folder/'dry_V1.report.html').is_file()
    report = json.loads((folder/'dry_V1.report.json').read_text(encoding='utf-8'))
    assert report['lyrics']['status'] == 'fallback' and report['lyrics']['file'] == lyrics.name
    assert '使用自动识别' in report['lyrics']['detail']
    assert report['mixing']['density']['applied']
    assert report['mixing']['engine'] == 'C+' and report['mixing']['readback_verified']
    assert report['mixing']['measured_output_true_peak_dbtp'] <= -.5
    assert report['output'] == str(folder/'dry_V1.wav') and 'vocal_stem' not in report and report['audio_analysis']['output']['lufs'] is not None
    assert set(report['stems']) == {'reference_vocal', 'instrumental', 'processed_vocal'}
    for key, channels in (('reference_vocal', 1), ('instrumental', 2), ('processed_vocal', 2)):
        path = folder/f'dry_V1_{key}.wav'
        assert Path(report['stems'][key]) == path
        meta = sf.info(path)
        assert (meta.samplerate, meta.channels, meta.subtype) == (44100, channels, 'FLOAT')
    wet, _ = sf.read(report['stems']['processed_vocal'], dtype='float32')
    assert len(wet) == sf.info(folder/'dry_V1.wav').frames and np.any(wet[:, 0] != wet[:, 1])
    assert js("document.querySelectorAll('#rp-summary dt').length") >= 7
    h.shot('done')

    # 等响默认关闭，开关即时生效，波形与播放位置保持原样。
    assert js("!switchOn(document.querySelector('#p-equal-loudness'))")
    assert not w.bridge.player.equal_loudness
    assert js("!document.querySelector('#loop-lane, #loop-editor, #p-loop')")
    original_wave = js('JSON.stringify(wave.tracks)')
    original_position = w.bridge.player.position
    h.click('#p-equal-loudness'); h.wait(100)
    assert w.bridge.player.equal_loudness and js("switchOn(document.querySelector('#p-equal-loudness'))")
    h.shot('equal-loudness-on')
    js("document.querySelector('#p-equal-loudness').focus(); 1"); h.key(Qt.Key_Space); h.wait(100)
    assert not w.bridge.player.equal_loudness and not js("switchOn(document.querySelector('#p-equal-loudness'))")
    assert original_position == w.bridge.player.position and original_wave == js('JSON.stringify(wave.tracks)')
    h.shot('equal-loudness-off')

    # 空格播放 / 暂停（真实按键）；切换音源保持位置
    h.js("document.activeElement.blur(); 1"); h.key(Qt.Key_Space); h.wait(700)
    assert w.bridge.player.playing and w.bridge.player.position > 0
    position = w.bridge.player.position
    h.click('.src[data-src="0"]'); h.wait(150); assert w.bridge.player.selected == 0 and w.bridge.player.position >= position
    h.key(Qt.Key_Space); h.wait(150); assert not w.bridge.player.playing

    # 草稿：调整参数后自动切到草稿并在后台更新当前位置
    draft_events = []
    w.bridge.draftState.connect(lambda payload: draft_events.append(json.loads(payload)))
    revision = w.bridge.draft_revision
    h.click('[data-sound-view=fine]')
    h.until("Object.keys(fineBase).length === 16 && !$('#sound-fine').hidden", 5)
    assert w.bridge.draft_revision == revision
    prior_reverb = js("soundPosition('mix_reverb')")
    js("$('#sound-mix_reverb').focus(); 1"); h.key(Qt.Key_Left)
    assert js('fineTuning.mix_reverb') == prior_reverb - 1
    h.until("['ready','error'].includes(document.querySelector('#player').dataset.cache)", 60)
    assert draft_events and draft_events[-1]['state'] == 'ready', draft_events
    assert w.bridge.player.selected == 1 and w.bridge.draft_range[1] > w.bridge.draft_range[0]
    h.shot('draft-ready')
    h.click('[data-sound-view=basic]')

    # 关闭预览后，编辑和跳转只更新参数及播放位置。再次启用才重新生成草稿。
    h.js("document.querySelector('#live-preview').focus(); 1"); h.key(Qt.Key_Space)
    h.until('state.sel === 2 && !switchOn(document.querySelector("#live-preview"))', 10)
    assert not w.bridge.live_preview and js("document.querySelector('.src[data-src=\"1\"]').disabled")
    assert js("localStorage.getItem('sv_live_preview')") == 'false'
    revision = w.bridge.draft_revision
    js("document.querySelector('#sound-beauty').focus(); 1"); h.key(Qt.Key_Up)
    h.click('#p-start'); h.click('.src[data-src="0"]'); h.wait(400)
    assert w.bridge.draft_revision == revision and not w.bridge.draft_timer.isActive()
    assert w.bridge.draft_worker is None and draft_events[-1]['state'] == 'empty'
    h.shot('preview-off-before')
    h.click('.src[data-src="2"]'); h.until('state.sel === 2', 10); h.shot('preview-off-after')
    h.click('#live-preview'); h.until("document.querySelector('#player').dataset.cache === 'ready'", 60)
    assert w.bridge.live_preview and w.bridge.player.selected == 1

    # 真实 VST3 替换人声压缩，切换设置自动更新当前草稿。
    plugin = ROOT/'plugins/ZL Compressor.vst3'
    before = w.bridge.player.tracks[1].copy()
    h.click('#btn-settings')
    with patch('shadowvox.gui_bridge.QFileDialog.getExistingDirectory', return_value=str(plugin)):
        h.click('#vst-add-folder')
    h.until("$('#vst-compression').options.length === 2", 5)
    h.reveal('#vst-compression')
    js("$('#vst-compression').focus(); 1")
    h.key(Qt.Key_Down)
    h.until("$('#vst-compression').dataset.saved.endsWith('ZL Compressor.vst3')", 10)
    assert w.bridge.plugin_assignments() == {}
    plugin_mode = '.vst-routes .set-line:has(#vst-compression) [data-vst-mode="plugin"]'
    builtin_mode = '.vst-routes .set-line:has(#vst-compression) [data-vst-mode="builtin"]'
    h.reveal(plugin_mode)
    js(f'$( {json.dumps(plugin_mode)} ).focus(); 1'); h.key(Qt.Key_Space)
    h.until("$('#vst-compression').dataset.enabled === 'true'", 10)
    h.until("$('#player').dataset.cache === 'ready'", 60)
    assert not np.allclose(before, w.bridge.player.tracks[1])
    h.shot('vst-assignments')
    h.key(Qt.Key_Escape)

    # 第二个版本：独立关闭母带密度，保留精细混响并仍走固定母带。
    h.click('#btn-settings'); h.click('[data-save-option=save_original_stems]')
    h.key(Qt.Key_Escape); h.wait(350)
    js('setSound({mixdown: 0}); 1')
    h.click('#go'); h.until('run.busy', 10); h.until('state.ready && !run.busy && !run.settling && current === 2')
    assert (folder/'dry_V2.wav').is_file()
    second_report = json.loads((folder/'dry_V2.report.json').read_text(encoding='utf-8'))
    assert set(second_report['stems']) == {'processed_vocal'}
    assert not (folder/'dry_V2_reference_vocal.wav').exists() and not (folder/'dry_V2_instrumental.wav').exists()
    dry_stereo, _ = sf.read(second_report['stems']['processed_vocal'], dtype='float32')
    assert np.isfinite(dry_stereo).all() and dry_stereo.shape[1] == 2
    assert second_report['options']['mix_reverb'] == (prior_reverb - 1) / 100
    mastering = second_report['mixing']
    assert mastering['enabled'] and mastering['engine'] == 'C+' and mastering['readback_verified']
    assert set(mastering['vst3']) == {'compression'}
    assert mastering['vst3']['compression']['name'] == 'ZL Compressor'
    assert mastering['compression_ratio'] is None
    assert not mastering['density']['applied'] and mastering['measured_output_true_peak_dbtp'] <= -.5
    h.click('#p-ver-btn'); h.wait(300); h.shot('versions')
    h.click('#ver-menu .menu-item:last-child'); h.until('current === 1', 30)
    assert js("document.querySelector('#rp-title').textContent").startswith('V1')
    h.click('#tab-report'); h.wait(900); h.shot('report')
    h.key(Qt.Key_Escape); assert js("document.querySelector('#tab-process').getAttribute('aria-pressed')") == 'true'

    # 弹窗：设置可用 Esc 关闭并把焦点还给品牌按钮
    h.click('#btn-settings'); h.wait(400); assert not js("document.querySelector('#settings').hidden")
    assert js("$('#vst-compression').value.endsWith('ZL Compressor.vst3')")
    h.click(builtin_mode)
    h.until("$('#vst-compression').dataset.enabled === 'false'", 10)
    assert w.bridge.plugin_assignments() == {}
    assert js("$('#vst-compression').value.endsWith('ZL Compressor.vst3')")
    h.until("$('#player').dataset.cache === 'ready'", 60)
    h.click(plugin_mode)
    h.until("$('#vst-compression').dataset.enabled === 'true'", 10)
    assert w.bridge.plugin_assignments() == {'compression': str(plugin)}
    h.until("$('#player').dataset.cache === 'ready'", 60)
    h.shot('settings'); h.key(Qt.Key_Escape); h.wait(300)
    assert js("document.querySelector('#settings').hidden && document.activeElement.id === 'btn-settings'")
    h.click('#dry-has-backing')
    h.until('!state.ready && params().dry_has_backing', 10)
    assert w.bridge.preview_cache is None
    changed_input = folder/'alternate-dry.wav'
    changed_input.write_bytes((selftest/'dry.wav').read_bytes())
    c = h.center('#in-dry')
    w.bridge.filesDropped.emit(json.dumps(dict(paths=[str(changed_input)], x=c.x(), y=c.y())))
    h.until("inputs.dry.endsWith('alternate-dry.wav') && !params().dry_has_backing", 10)

    w.bridge.filesDropped.emit(json.dumps(dict(paths=[str(selftest/'dry.wav'), str(changed_input)], x=c.x(), y=c.y())))
    h.wait(250)
    assert js("inputs.dry.endsWith('alternate-dry.wav')")

    evidence['passed'] = True
    (OUT/'result.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(evidence, ensure_ascii=False))
    w.close(); h.app.quit()


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    C.DATA_ROOT=OUT/'profile';C.DATA_ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as folder, \
         patch.object(Bridge, 'plugin_index', return_value=Path(folder)/'plugins.json'), \
         patch('shadowvox.gui.QSettings',side_effect=lambda *args: QSettings(str(OUT/'window.ini'),QSettings.Format.IniFormat)):
        check_gui()


if __name__ == '__main__':
    run()
