"""实际 Qt 窗口：紧凑默认、边界、处理顺序、开关范围和尺寸迁移。"""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import test_gui as base
from shadowvox import __version__, config as C, gui as gui_module
from shadowvox.gui import DEFAULT_WINDOW, WINDOW_LAYOUT
from PySide6.QtCore import QPoint, QSettings, QSize, Qt

OUT = ROOT/'out/releases'/__version__/'ui'


def measure(h):
    return h.jsj('''(() => {
      const rect=s=>{const r=document.querySelector(s).getBoundingClientRect();return {left:r.left,right:r.right,top:r.top,bottom:r.bottom,width:r.width,height:r.height};};
      const c=document.querySelector('.content'), go=rect('#go'), player=rect('.player');
      const rack=rect('.rack'), out=rect('#out-card'), presets=rect('.presets'), genre=rect('#genre-button');
      const views=rect('.sound-views'), mix=rect('.mix-row');
      const pads=[...document.querySelectorAll('.sound-controls:not([hidden]) .xy-field')].map(e=>e.getBoundingClientRect());
      const content=c.getBoundingClientRect();
      return {width:innerWidth,height:innerHeight,left:player.left,right:innerWidth-player.right,
        leftMismatch:Math.abs(go.left-player.left),rightMismatch:Math.abs(go.right-player.right),
        tabMismatch:Math.abs(rect('#tab-report').right-player.right),
        deckTopDelta:Math.max(Math.abs(out.top-presets.top),Math.abs(genre.top-presets.top)),
        deckBottomDelta:Math.max(Math.abs(out.bottom-presets.bottom),Math.abs(genre.bottom-presets.bottom)),
        deckHeightDelta:Math.max(Math.abs(out.height-presets.height),Math.abs(genre.height-presets.height)),
        genreRightMismatch:Math.abs(genre.right-rack.right),
        viewsInnerRightMismatch:Math.abs(views.right-mix.right),
        scroll:c.scrollHeight,client:c.clientHeight,overflow:c.scrollWidth-c.clientWidth,
        gap:go.top-Math.max(...[...document.querySelectorAll('.rack')].map(e=>e.getBoundingClientRect().bottom)),
        stages:[...document.querySelectorAll('.sound-controls:not([hidden]) .axis-label, .mix-row .axis-label')].map(e=>e.textContent),
        squares:pads.map(a=>[a.width,a.height]), sameRow:pads[0].top===pads[1].top,
        mixBelow:mix.top>=Math.max(...pads.map(a=>a.bottom)),
        allControlsVisible:pads.every(a=>a.top>=content.top-1) && mix.bottom<=content.bottom+1,
        clipped:[...document.querySelectorAll('.axis-label,.rack-title,.key-labeled span,.chip:not([data-filled="true"]) .mq')].filter(e=>{
          if (!e.getClientRects().length) return false;
          const a=e.getBoundingClientRect(), b=e.closest('.xy-control,.mix-row,.rack-head,.key-labeled,.chip-name').getBoundingClientRect();
          return a.left<b.left-1 || a.right>b.right+1;
        }).map(e=>e.textContent)};
    })()''')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    C.DATA_ROOT=OUT/'profile'; C.DATA_ROOT.mkdir(exist_ok=True)
    # 显式组织名的 Qt 构造器仍会使用注册表；这里只将窗口设置指向真实临时 INI。
    def window_settings(*args):
        return QSettings(str(OUT/'window.ini'),QSettings.Format.IniFormat)
    with patch.object(gui_module,'QSettings',side_effect=window_settings):
        check(window_settings())


def check(settings):
    settings.remove('window/layout')
    settings.setValue('window/size',QSize(1080,780)); settings.setValue('window/pos',QPoint(40,40))
    settings.sync()
    os.environ.pop('SHADOWVOX_WINDOW',None)
    base.OUT=OUT
    h=base.Harness(); w=h.window
    h.until('bridge !== null',20)
    h.js('localStorage.clear(); 1');w.view.reload();h.wait(1000);h.target=w.view.focusProxy()
    h.until('bridge !== null',20)
    assert (w.width(),w.height())==DEFAULT_WINDOW
    evidence={'default':measure(h),'old_geometry_migrated':True}
    assert evidence['default']['stages']==['修正','美化','融合','比例','母带密度']
    assert max(evidence['default']['deckTopDelta'], evidence['default']['deckBottomDelta'],
               evidence['default']['deckHeightDelta'], evidence['default']['genreRightMismatch'],
               evidence['default']['viewsInnerRightMismatch']) <= 1, evidence['default']
    assert h.js('P.correction === 50 && P.beauty === 50 && P.fusion === 50 && P.ratio === 0 && P.mixdown === 100')
    assert h.js('params().alignment_language === "auto" && $("#alignment-language .set-select-text").textContent === "自动识别"')
    assert h.js('!document.querySelector("select, input[type=checkbox], input[type=color]")')
    assert h.js('$("#sound-fine").hidden && $$("#sound-basic .xy-field").every(e => e.style.getPropertyValue("--x") === "50%" && e.style.getPropertyValue("--y") === "50%")')
    h.shot('default')

    # 对齐稳定性 + 曲风居中浮层（无额外行）+ 焦点恢复 + 快速往返过渡
    before_genre = h.jsj('''(() => {
      const r = s => document.querySelector(s).getBoundingClientRect();
      return { rackH: r('.rack').height, presetsL: r('.presets').left, genreW: r('#genre-button').width,
        genreR: r('#genre-button').right, viewsW: r('.sound-views').width, viewsR: r('.sound-views').right };
    })()''')
    h.js('setSound({correction: 68, mixdown: 82}); 1')
    h.click('#genre-button'); h.click('[data-genre="抒情流行"]'); h.wait(260)
    genre_check = h.jsj('''(() => {
      const r = s => document.querySelector(s).getBoundingClientRect();
      const stage = r('#sound-stage'), card = r('#genre-card'), rack = r('.rack');
      const presets = r('.presets'), genre = r('#genre-button'), mix = r('.mix-row');
      return {
        hasBanner: Boolean(document.querySelector('#genre-banner')),
        panelHidden: document.querySelector('#genre-panel').getAttribute('aria-hidden'),
        panelInert: document.querySelector('#genre-panel').inert,
        stackInert: document.querySelector('#sound-views-stack').inert,
        mixDisabled: document.querySelector('#sound-mixdown').disabled,
        title: document.querySelector('#genre-panel-title').textContent,
        desc: document.querySelector('#genre-panel-desc').textContent,
        rackH: rack.height, presetsL: presets.left, genreW: genre.width, genreR: genre.right,
        genreH: genre.height, presetsH: presets.height,
        centerDx: Math.abs((card.left + card.width / 2) - (stage.left + stage.width / 2)),
        centerDy: Math.abs((card.top + card.height / 2) - (stage.top + stage.height / 2)),
        cardInsideStage: card.left >= stage.left - 1 && card.right <= stage.right + 1 && card.top >= stage.top - 1 && card.bottom <= stage.bottom + 1,
        mixBelowStage: mix.top >= stage.bottom - 1,
        cardShadow: getComputedStyle($('#genre-card')).boxShadow,
        controlsOpacity: Number(getComputedStyle($('#sound-views-stack')).opacity),
      };
    })()''')
    assert not genre_check['hasBanner'] and genre_check['panelHidden'] == 'false' and not genre_check['panelInert'], genre_check
    assert genre_check['stackInert'] and genre_check['mixDisabled'], genre_check
    assert genre_check['title'] == '曲风 · 抒情流行' and genre_check['desc'] == '自然修音，温暖长尾', genre_check
    assert abs(genre_check['rackH'] - before_genre['rackH']) <= 1, (before_genre, genre_check)
    assert abs(genre_check['presetsL'] - before_genre['presetsL']) <= 1, (before_genre, genre_check)
    assert abs(genre_check['genreW'] - before_genre['genreW']) <= 1, (before_genre, genre_check)
    assert abs(genre_check['genreR'] - before_genre['genreR']) <= 1, (before_genre, genre_check)
    assert abs(genre_check['genreH'] - genre_check['presetsH']) <= 1, genre_check
    assert genre_check['centerDx'] <= 2 and genre_check['centerDy'] <= 2 and genre_check['cardInsideStage'], genre_check
    assert genre_check['cardShadow'] == 'none' and .5 <= genre_check['controlsOpacity'] < 1, genre_check
    h.js('setSound({correction: 12, mixdown: 10}); 1')
    assert h.js('P.correction === 68 && P.mixdown === 82')
    h.shot('genre-basic-741')
    # 键盘切回手动并验证焦点落点与参数恢复
    h.js('document.querySelector("#genre-unlock").focus(); 1')
    assert h.js('document.activeElement.id === "genre-unlock"')
    h.key(Qt.Key_Return); h.wait(260)
    unlock_state = h.jsj('({activeGenre, corr: P.correction, mix: P.mixdown, stackInert: $("#sound-views-stack").inert, panelInert: $("#genre-panel").inert, activeId: document.activeElement?.id || "", activeView: document.activeElement?.dataset?.soundView || "", activeTag: document.activeElement?.tagName || ""})')
    assert unlock_state['activeGenre'] == '' and unlock_state['corr'] == 68 and unlock_state['mix'] == 82 and not unlock_state['stackInert'] and unlock_state['panelInert'] and unlock_state['activeView'] == 'basic', unlock_state
    # 验证过渡动效：正常模式触发短过渡，快速往返可中断且无残留，拖动和 reduced-motion 不触发视图动画
    started_anims = h.js('''(() => {
      showSoundView('fine');
      const count = document.querySelector('#sound-fine').getAnimations().length;
      showSoundView('basic'); showSoundView('fine'); showSoundView('basic');
      setActiveGenre('摇滚', true); setActiveGenre('', true); setActiveGenre('舞曲', true); setActiveGenre('', true);
      return count;
    })()''')
    assert started_anims >= 1 or h.js('reducedMotion()'), started_anims
    h.wait(300)
    assert h.js('soundView === "basic" && !$("#sound-basic").hidden && $("#sound-fine").hidden && activeGenre === "" && $("#genre-panel").inert && $("#sound-stage").style.overflow === ""')
    reduced_ok = h.js('''(() => {
      const sheet = [...document.styleSheets].find(s => s.href && s.href.endsWith('style.css'));
      const rule = [...sheet.cssRules].find(r => r.conditionText && r.conditionText.includes('prefers-reduced-motion'));
      const cssOk = Boolean(rule && rule.cssText.includes('transition-duration: 1ms') && rule.cssText.includes('transition-delay: 0s'));
      const orig = RM.matches;
      Object.defineProperty(RM, 'matches', { configurable: true, get: () => true });
      showSoundView('fine');
      const noAnim = document.querySelector('#sound-fine').getAnimations().length === 0;
      showSoundView('basic');
      Object.defineProperty(RM, 'matches', { configurable: true, get: () => orig });
      return cssOk && noAnim;
    })()''')
    assert reduced_ok
    drag_anims = h.js('''(() => {
      setSound({correction: 50, mixdown: 100});
      return ['#sound-stage','#sound-basic','#sound-fine','#genre-card'].reduce((n, s) => n + document.querySelector(s).getAnimations().length, 0);
    })()''')
    assert drag_anims == 0, drag_anims
    evidence['genre_centered'] = genre_check
    evidence['transitions_and_reduced_motion'] = True

    ratio_field='.xy-field[data-x=ratio]'
    h.click('[data-help=sound]'); h.wait(250)
    assert h.js('document.querySelector("#help").textContent.includes("十六条独立调节轴")')
    h.shot('output-help'); h.key(Qt.Key_Escape)
    assert h.js('document.activeElement.dataset.help')=='sound'
    evidence['output_help_and_focus']=True

    evidence['windows']={}
    for width,height in [(720,600),(900,680),(953,680),(954,680),(955,680),(1080,780)]:
        w.resize(width,height); h.wait(350)
        h.js('document.querySelector(".content").scrollTop=0; 1')
        stats=measure(h)
        assert stats['overflow']<=1 and not stats['clipped'],stats
        assert abs(stats['left']-stats['right'])<=1,stats
        assert max(stats['leftMismatch'],stats['rightMismatch'],stats['tabMismatch'])<=1,stats
        assert stats['sameRow'] and stats['mixBelow'],stats
        assert all(abs(w-h)<=1 for w,h in stats['squares']) and abs(stats['squares'][0][0]-stats['squares'][1][0])<=1,stats
        evidence['windows'][f'{width}x{height}']=stats
        h.shot(f'window-{width}')
        h.js('document.querySelector(".content").scrollTop=9999; 1');h.wait(200)
        at_bottom=measure(h)
        assert at_bottom['allControlsVisible'] and 12<=at_bottom['gap']<=40,at_bottom
        if width in (720,900):
            h.shot(f'controls-{width}')
        if width==900:
            h.move(h.center(ratio_field+' .xy-point'))
            assert h.js('getComputedStyle(document.querySelector(".xy-field[data-x=ratio] .xy-tip")).visibility === "visible"')
            h.shot('controls-hover')
            thumb=h.jsj('(()=>{const r=document.querySelector(".mix-marks").getBoundingClientRect();return [r.right,document.querySelector("#sound-mixdown").getBoundingClientRect().y+13]})()')
            h.move(QPoint(round(thumb[0]),round(thumb[1])))
            assert h.js('getComputedStyle(document.querySelector(".mix-tip")).visibility === "visible"')
            h.move(QPoint(4,4))
    w.resize(*DEFAULT_WINDOW);w.view.setZoomFactor(1.25);h.wait(350)
    zoom=measure(h)
    assert zoom['overflow']<=1 and not zoom['clipped'],zoom
    assert max(zoom['leftMismatch'],zoom['rightMismatch'])<=1,zoom
    h.shot('zoom125');evidence['zoom125']=zoom
    h.js('document.querySelector(".content").scrollTop=9999; 1');h.wait(200)
    assert measure(h)['allControlsVisible']
    h.shot('controls-zoom125')
    evidence['fine'] = {}
    plot_rects = '''selector => {
      const stage = $('#sound-stage').getBoundingClientRect();
      return $$(selector).map(el => {
        const r = el.getBoundingClientRect();
        return [r.left - stage.left, r.top - stage.top, r.width, r.height];
      });
    }'''
    for width, height in (DEFAULT_WINDOW, (720, 600), (1080, 780)):
        w.view.setZoomFactor(1.25 if width == 720 else 1.)
        w.resize(width, height); h.wait(350)
        h.js("showSoundView('basic'); 1"); h.wait(220)
        h.js('$(".content").scrollTop = 0; 1')
        original = h.jsj(f'({plot_rects})("#sound-basic .xy-field")')
        h.click('[data-sound-view=fine]')
        h.until("!$('#sound-fine').hidden && Object.keys(fineBase).length === 16", 5)
        h.wait(220)
        stats = measure(h)
        assert stats['overflow'] <= 1 and not stats['clipped'], stats
        assert max(stats['deckTopDelta'], stats['deckBottomDelta'], stats['deckHeightDelta'],
                   stats['genreRightMismatch'], stats['viewsInnerRightMismatch']) <= 1, stats
        assert len(stats['squares']) == 8 and all(abs(a-b) <= 1 for a,b in stats['squares']), stats
        subdivided = h.jsj(f'({plot_rects})("#sound-fine .fine-quadrants")')
        assert len(original) == len(subdivided) == 2
        assert all(max(abs(a-b) for a,b in zip(before, after)) <= 1
                   for before, after in zip(original, subdivided)), (original, subdivided)
        fine_meta = h.jsj('''(() => {
          const pads = $$('#sound-fine .xy-field').map(e => e.getBoundingClientRect());
          const labels = $$('#sound-fine .axis-label');
          const wrongAxis = labels.filter(el => {
            const scale = $('.xy-scale', el.closest('.xy-field'));
            const bounds = scale.getBoundingClientRect();
            const r = el.getBoundingClientRect();
            const xAxis = bounds.bottom - parseFloat(getComputedStyle(scale, '::before').bottom);
            return el.dataset.axis === 'x' ? Math.abs((r.top + r.bottom) / 2 - xAxis) > 1
                                          : Math.abs(r.bottom - bounds.top) > 1;
          });
          return {
            rows: new Set(pads.map(r => Math.round(r.top))).size,
            groups: $$('#sound-fine .fine-quadrants').map(group => $$('.xy-field', group).length),
            dividers: [0, 4].map(i => [pads[i + 1].left - pads[i].right, pads[i + 2].top - pads[i].bottom]),
            misplacedLabels: wrongAxis.length,
            verticalLabels: labels.filter(el => getComputedStyle(el).writingMode !== 'horizontal-tb').length,
            minLabelFont: Math.min(...labels.map(el => parseFloat(getComputedStyle(el).fontSize))),
          };
        })()''')
        assert fine_meta['rows'] == 2 and fine_meta['groups'] == [4, 4], fine_meta
        assert not fine_meta['verticalLabels'] and not fine_meta['misplacedLabels'], fine_meta
        assert fine_meta['minLabelFont'] >= 12 and all(0 < gap <= 2 for g in fine_meta['dividers'] for gap in g), fine_meta
        if width == DEFAULT_WINDOW[0]:
            assert stats['allControlsVisible'], stats
            h.move(h.center('#sound-fine .xy-field[data-x=strength] .xy-point'))
            assert h.js('getComputedStyle($("#sound-fine .xy-field[data-x=strength] .xy-tip")).visibility === "visible" && $("#sound-fine .xy-field[data-x=strength] .xy-tip").textContent.includes("音高修正") && $("#sound-fine .xy-field[data-x=strength] .xy-tip").textContent.includes("短音跟随")')
            h.move(QPoint(4, 4))
            # 精细视图键盘调节与完整可访问名称验证
            h.js('$("#sound-denoise_strength").focus(); 1')
            assert h.js('$("#sound-denoise_strength").getAttribute("aria-label") === "降噪力度"')
            prev_dn = h.js('soundPosition("denoise_strength")')
            h.key(Qt.Key_Left)
            assert h.js('fineTuning.denoise_strength') == prev_dn - 1
            h.key(Qt.Key_Right)
            h.js('delete fineTuning.denoise_strength; store.set("fine_tuning", fineTuning); paint(); 1')
            h.click('#genre-button'); h.click('[data-genre="摇滚"]'); h.wait(260)
            h.shot('genre-fine-741')
            h.js('theme.apply("dark", theme.palette); 1'); h.wait(150)
            h.shot('genre-fine-dark-741')
            h.js('theme.apply("light", theme.palette); 1'); h.wait(150)
            theme_text_check = h.jsj('''(() => {
              const sample = () => {
                const cs = getComputedStyle(document.documentElement);
                return ['--text', '--muted', '--faint'].map(k => {
                  const probe = document.createElement('span');
                  probe.style.color = `var(${k})`;
                  document.body.appendChild(probe);
                  const rgb = getComputedStyle(probe).color;
                  probe.remove();
                  return rgb;
                });
              };
              theme.apply('light', 'rose'); const roseL = sample();
              theme.apply('light', 'moss'); const mossL = sample();
              theme.apply('light', 'indigo'); const indigoL = sample();
              theme.apply('dark', 'rose'); const roseD = sample();
              theme.apply('dark', 'moss'); const mossD = sample();
              theme.apply('light', 'rose');
              return { roseL, mossL, indigoL, roseD, mossD };
            })()''')
            assert all(a != b for a, b in zip(theme_text_check['roseL'], theme_text_check['mossL'])), theme_text_check
            assert all(a != b for a, b in zip(theme_text_check['mossL'], theme_text_check['indigoL'])), theme_text_check
            assert all(a != b for a, b in zip(theme_text_check['roseD'], theme_text_check['mossD'])), theme_text_check
            evidence['theme_text_colors'] = theme_text_check
            h.click('#genre-unlock'); h.wait(260)
        if width == 720:
            h.js('$(".content").scrollTop = 9999; 1')
        h.shot(f'fine-{width}')
        stats['fine_meta'] = fine_meta
        evidence['fine'][str(width)] = stats
    h.click('[data-sound-view=basic]')
    dry = ROOT/'tools/_selftest/dry.wav'
    h.js(f"chooseInput('dry', {json.dumps(str(dry))}); 1")
    h.until("inputs.dry && !document.querySelector('#dry-has-backing').disabled",10)
    h.js("document.querySelector('#dry-has-backing').focus(); 1")
    h.key(Qt.Key_Space)
    assert h.js("params().dry_has_backing && document.activeElement.id === 'dry-has-backing'")
    h.shot('dry-backing-checked')
    w.view.setZoomFactor(1.);w.resize(960,700);h.wait(200);w.close()
    settings.sync()
    assert settings.value('window/layout',0,type=int)==WINDOW_LAYOUT
    C.DATA_ROOT=OUT/'reopen-profile';C.DATA_ROOT.mkdir(exist_ok=True)
    second=base.Harness()
    assert (second.window.width(),second.window.height())==(960,700)
    second.window.close();second.app.quit()
    evidence['manual_geometry_restored']=True;evidence['passed']=True
    (OUT/'checks.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(evidence,ensure_ascii=True),flush=True)


if __name__=='__main__':
    main()
