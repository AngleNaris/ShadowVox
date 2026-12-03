/* ShadowVox 前端：界面状态在这里，真实处理与音频经 QWebChannel 交给 Python。
   交互逻辑沿用 ShadowBuster：记住参数、预设槽、旁路整块变淡、缺项红框、按钮即进度、成功静默。 */
'use strict';
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const switchOn = el => el.getAttribute('aria-checked') === 'true';
const RM = matchMedia('(prefers-reduced-motion: reduce)');
const reducedMotion = () => RM.matches;
const EASE = 'cubic-bezier(.25,.6,.35,1)';
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const store = {
  get(k, d) { try { const v = localStorage.getItem('sv_' + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('sv_' + k, JSON.stringify(v)); } catch (e) { /* 存储不可用时只影响记忆 */ } },
};
let bridge = null;
const call = (name, ...args) => new Promise(res => (bridge ? bridge[name](...args, res) : res(undefined)));
const theme = window.ShadowTheme;

/* 读屏播报：先清空，下一帧再写入，保证相同文字也会重读 */
function announce(text) {
  const live = $('#live'); live.textContent = '';
  requestAnimationFrame(() => { live.textContent = text; });
}
/* 缺项：控件内部红框闪一次并播报；不常驻警示 */
function markNeed(el) {
  announce('缺少输入：' + el.dataset.need);
  el.classList.remove('need'); void el.offsetWidth; el.classList.add('need');
  clearTimeout(el._need); el._need = setTimeout(() => el.classList.remove('need'), 1400);
}
const clock = (s, ms = false) => {
  s = Math.max(0, s || 0);
  const m = Math.floor(s / 60), sec = s - m * 60;
  return ms ? `${String(m).padStart(2, '0')}:${sec.toFixed(3).padStart(6, '0')}` : `${String(m).padStart(2, '0')}:${String(Math.floor(sec)).padStart(2, '0')}`;
};

/* ═══ 参数表：唯一来源；默认值与已确认的处理链一致 ═══ */
const pct = v => `${Math.round(v)}%`;
const BASIC_PARAMS = {
  correction: { name: '修正', min: 0, max: 100, step: 1, def: 50, fmt: pct },
  beauty: { name: '美化', min: 0, max: 100, step: 1, def: 50, fmt: pct },
  fusion: { name: '融合', min: 0, max: 100, step: 1, def: 50, fmt: pct },
  ratio: { name: '比例', min: -100, max: 100, step: 1, def: 0,
    fmt: v => v ? `${v > 0 ? '靠前' : '靠后'} ${Math.abs(v)}` : '平衡' },
  mixdown: { name: '母带密度', min: 0, max: 100, step: 1, def: 100, fmt: pct },
};
const fineAxis = (name, def, max = 100, min = 0, step = 1, fmt = pct) => ({ name, min, max, step, def, fmt });
const cents = v => `${v} 音分`;
const FINE_PARAMS = {
  denoise_strength: fineAxis('降噪力度', 100),
  mix_lowcut_hz: fineAxis('低切频率', 75, 180, 0, 1, v => `${v} Hz`),
  strength: fineAxis('音高修正', 75),
  register_detail: fineAxis('短音跟随', 0),
  rhythm_strength: fineAxis('节奏修正', 100),
  rhythm_max_rate: fineAxis('变时上限', 16, 30, 1),
  max_shift_cents: fineAxis('最大移调', 450, 450, 50, 5, cents),
  large_note_limit_cents: fineAxis('大音差阈值', 300, 600, 100, 5, cents),
  mix_eq: fineAxis('均衡力度', 100, 200),
  mix_harmonics: fineAxis('谐波增厚', 100, 150),
  mix_compression: fineAxis('压缩力度', 100, 150),
  mix_deess: fineAxis('去齿力度', 100, 150),
  mix_reverb: fineAxis('混响量', 100, 200),
  mix_delay: fineAxis('延时量', 100, 150),
  vocal_gain_db: fineAxis('人声音量', 0, 12, -12, .1, v => `${v > 0 ? '+' : ''}${v.toFixed(1)} dB`),
  mix_duck: fineAxis('伴奏避让', 100, 140),
};
const PARAMS = { ...BASIC_PARAMS, ...FINE_PARAMS };
const FINE_PANELS = [
  [
    ['干声清理', 'denoise_strength', 'mix_lowcut_hz'],
    ['音准', 'strength', 'register_detail'],
    ['节奏', 'rhythm_strength', 'rhythm_max_rate'],
    ['修音保护', 'max_shift_cents', 'large_note_limit_cents'],
  ],
  [
    ['音色', 'mix_eq', 'mix_harmonics'],
    ['动态', 'mix_compression', 'mix_deess'],
    ['空间', 'mix_reverb', 'mix_delay'],
    ['人声与伴奏', 'vocal_gain_db', 'mix_duck'],
  ],
];
const LEGACY_KEYS = {
  correction: ['strength', 'rhythm_strength', 'denoise_strength', 'rhythm', 'denoise', 'declip'],
  beauty: ['mix_lowcut_hz', 'mix_eq', 'mix_compression', 'mix_deess'],
  fusion: ['mix_duck', 'mix_reverb', 'mix_delay'],
  ratio: ['vocal_gain_db'],
  mixdown: [],
};
const LEGACY_SWITCHES = ['rhythm', 'denoise', 'declip'];
const legacyKeys = Object.values(LEGACY_KEYS).flat();
const FINE_GROUPS = {
  correction: [...LEGACY_KEYS.correction, 'register_detail', 'rhythm_max_rate', 'max_shift_cents', 'large_note_limit_cents'],
  beauty: [...LEGACY_KEYS.beauty, 'mix_harmonics'],
  fusion: LEGACY_KEYS.fusion,
  ratio: LEGACY_KEYS.ratio,
  mixdown: [],
};
function savedLegacy() {
  const saved = store.get('legacy_params', null);
  if (saved !== null) return saved;
  const pairs = legacyKeys.map(k => [k, store.get((LEGACY_SWITCHES.includes(k) ? 'switch_' : 'param_') + k, null)]);
  return Object.fromEntries(pairs.filter(([, v]) => v !== null));
}
const HELP = [
  ['修正', '联动干声降噪、削波修复、节奏对齐和音高校正。启用后，按原唱的演唱区间静音干声空档。'],
  ['美化', '调节人声本身的音色和动态，联动低切、均衡、双级压缩、去齿音和增厚。'],
  ['融合', '联动混响、延时和伴奏避让。演唱时给人声腾出空间，高档更容易听到句尾混响。'],
  ['比例', '调节人声相对伴奏的前后位置，范围为 −6 到 +6 dB。中点为平衡，靠前 35 对应 +2.1 dB。'],
  ['母带密度', '调节人声和伴奏合成后的多段压缩密度。手动模式以 −8 LUFS-I / −1.0 dBTP 为目标，持续限幅过重时会保留更多动态。'],
  ['精细调节', '十六条独立调节轴。简洁视图显示最接近的联动力度，精调值会保留。调整简洁视图的一条轴时，该组参数会按新力度联动。最大移调限制修正量，大音差阈值保护偏离参考较远的音符。'],
  ['人声 EQ', '独立五段人声均衡（低频 160Hz、质感 350Hz、中频 1.2kHz、清晰 3.2kHz、空气 8.5kHz），支持拖动曲线节点与实时草稿试听；提升低频时会自动放宽低切保护以保留胸腔质感。'],
  ['曲风预设', '应用一套包含修音和混音的独立配方。点击「切回手动调节」可恢复之前的手动设置。'],
];
const AUDITION = '拖动方形调节点可同时调整两轴，也可按 Tab 选中一项，再用方向键微调。开启「实时预览」后，调参会在后台更新播放位置附近的草稿。要保存新设置，请再次生成成品。';

const VOCAL_EQ_BANDS = [
  { key: 'low', name: '低频', freq: 160, freqLabel: '160 Hz', kind: 'low_shelf', q: 0.7 },
  { key: 'low_mid', name: '质感', freq: 350, freqLabel: '350 Hz', kind: 'bell', q: 0.9 },
  { key: 'mid', name: '中频', freq: 1200, freqLabel: '1.2 kHz', kind: 'bell', q: 1.0 },
  { key: 'presence', name: '清晰', freq: 3200, freqLabel: '3.2 kHz', kind: 'bell', q: 0.9 },
  { key: 'air', name: '空气', freq: 8500, freqLabel: '8.5 kHz', kind: 'high_shelf', q: 0.7 },
];
const VOCAL_EQ_PRESETS = [
  { name: '默认平坦', values: { low: 0, low_mid: 0, mid: 0, presence: 0, air: 0 } },
  { name: '厚实质感', values: { low: 3.0, low_mid: 1.5, mid: 0, presence: -0.5, air: -1.0 } },
  { name: '温暖男声', values: { low: 2.5, low_mid: 1.0, mid: 0.5, presence: 0, air: -0.5 } },
  { name: '清亮通透', values: { low: -1.0, low_mid: -1.0, mid: 0.5, presence: 2.0, air: 2.0 } },
  { name: '贴耳人声', values: { low: 1.0, low_mid: 0, mid: 1.5, presence: 2.0, air: 0.5 } },
];
const snapEq = v => {
  const n = Number(v);
  return Number.isFinite(n) ? +clamp(Math.round(n * 2) / 2, -6, 6).toFixed(1) : 0;
};
const sanitizeVocalEq = raw => Object.fromEntries(VOCAL_EQ_BANDS.map(b => [b.key, snapEq(raw?.[b.key] ?? 0)]));
let vocalEq = sanitizeVocalEq(store.get('vocal_eq', {}));
const hasVocalEq = () => VOCAL_EQ_BANDS.some(b => Math.abs(vocalEq[b.key]) >= 0.05);

const P = {};
let legacy = savedLegacy();
let fineTuning = store.get('fine_tuning', {}), fineBase = {}, linkedReadback = {}, soundRequest = null;
let soundView = store.get('sound_view', 'basic') === 'fine' ? 'fine' : 'basic';
let requestedSoundView = soundView;
const hasLegacy = key => LEGACY_KEYS[key]?.some(k => Object.hasOwn(legacy, k));
const hasFine = key => FINE_GROUPS[key]?.some(k => Object.hasOwn(fineTuning, k));
for (const [k, d] of Object.entries(BASIC_PARAMS)) P[k] = snapTo(store.get('param_' + k, d.def), d);
function snapTo(v, d) {
  v = Number(v); if (!Number.isFinite(v)) v = d.def;
  return +clamp(Math.round((v - d.min) / d.step) * d.step + d.min, d.min, d.max).toFixed(4);
}
const params = () => ({ ...P, ...legacy, mix_effects: true, fine_tuning: fineTuning, genre_preset: activeGenre,
  dry_has_backing: switchOn($('#dry-has-backing')), alignment_language: $('#alignment-language').value,
  ...(hasVocalEq() ? { vocal_eq: { ...vocalEq } } : {}) });
const saveOptions = () => Object.fromEntries($$('[data-save-option]').map(el => [el.dataset.saveOption, switchOn(el)]));

/* ═══ 监听音量：上下拖动、滚轮、方向键、双击复位 ═══ */
function makeKnob(el, d, value, onChange) {
  el.classList.add('knob-wrap'); el.tabIndex = 0; el.setAttribute('role', 'slider');
  el.innerHTML = '<span class="knob-ring"></span><span class="knob-cap"></span><span class="knob-tick"></span>';
  el.setAttribute('aria-valuemin', d.min); el.setAttribute('aria-valuemax', d.max);
  const render = () => {
    el.style.setProperty('--v', (value - d.min) / (d.max - d.min));
    el.setAttribute('aria-valuenow', value); el.setAttribute('aria-valuetext', d.fmt(value));
  };
  const set = v => {
    v = snapTo(v, d);
    if (v === value) return;
    value = v; render(); onChange(v);
  };
  let drag = null;
  el.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    el.setPointerCapture(e.pointerId); el.focus({ preventScroll: true });
    drag = { y: e.clientY, v: value }; el.classList.add('dragging'); e.preventDefault();
  });
  el.addEventListener('pointermove', e => {
    if (!drag) return;
    set(drag.v + (drag.y - e.clientY) * (d.max - d.min) / (e.shiftKey ? 800 : 200));
  });
  const end = () => { drag = null; el.classList.remove('dragging'); };
  el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
  el.addEventListener('wheel', e => { e.preventDefault(); set(value + (e.deltaY < 0 ? d.step : -d.step)); }, { passive: false });
  el.addEventListener('dblclick', () => set(d.def));
  el.addEventListener('keydown', e => {
    const steps = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 5, PageDown: -5 }[e.key];
    if (steps) set(value + steps * d.step);
    else if (e.key === 'Home') set(d.min);
    else if (e.key === 'End') set(d.max);
    else return;
    e.preventDefault();
  });
  render();
}

/* ═══ 声音处理 ═══ */
const soundInput = key => $(`#sound-${key}`);
const soundPosition = key => Object.hasOwn(P, key)
  ? (hasFine(key) || hasLegacy(key) ? linkedReadback[key] ?? P[key] : P[key])
  : snapTo(fineTuning[key] ?? fineBase[key] ?? PARAMS[key].def, PARAMS[key]);
const soundValue = key => PARAMS[key].fmt(soundPosition(key)) + (hasFine(key) ? ' · 含精调' : hasLegacy(key) ? ' · 旧设置' : '');
const soundFraction = key => (soundPosition(key) - PARAMS[key].min) / (PARAMS[key].max - PARAMS[key].min);

async function refreshSound() {
  if (!bridge) return;
  const request = call('soundParameters', { ...params(), genre_preset: '', fine_tuning: { ...fineTuning } });
  soundRequest = request;
  const values = await request;
  if (soundRequest !== request) return;
  soundRequest = null;
  if (values?.fine) {
    fineBase = values.fine;
    linkedReadback = values.basic;
  }
  if (requestedSoundView !== soundView) renderSoundView(requestedSoundView);
  else paint();
}

let soundViewAnims = [], genreCardAnim = null;
const motionMs = (token, fallback) => parseFloat(getComputedStyle(document.documentElement).getPropertyValue(token)) || fallback;

function cancelSoundViewAnims() {
  for (const anim of soundViewAnims) anim.cancel();
  soundViewAnims = [];
  const stage = $('#sound-stage');
  if (stage) stage.style.overflow = '';
}

function showSoundView(view) {
  requestedSoundView = view;
  if (!soundRequest) renderSoundView(view);
}

function renderSoundView(view) {
  if (view === soundView) return;
  const dir = view === 'fine' ? 1 : -1;
  const stage = $('#sound-stage');
  const fromHeight = stage ? stage.getBoundingClientRect().height : 0;
  cancelSoundViewAnims();
  soundView = view;
  store.set('sound_view', view);
  paint();
  if (!stage || reducedMotion()) return;
  const duration = motionMs('--dur', 160);
  const incoming = $(view === 'fine' ? '#sound-fine' : '#sound-basic');
  const toHeight = stage.getBoundingClientRect().height;
  if (incoming) {
    soundViewAnims.push(incoming.animate(
      [{ opacity: 0.01, transform: `translateX(${dir * 8}px)` }, { opacity: 1, transform: 'none' }],
      { duration, easing: EASE },
    ));
  }
  if (fromHeight > 0 && Math.abs(fromHeight - toHeight) > 1) {
    stage.style.overflow = 'hidden';
    const heightAnim = stage.animate(
      [{ height: `${fromHeight}px` }, { height: `${toHeight}px` }],
      { duration, easing: EASE },
    );
    const cleanup = () => { if (soundViewAnims.includes(heightAnim)) stage.style.overflow = ''; };
    heightAnim.addEventListener('finish', cleanup);
    heightAnim.addEventListener('cancel', cleanup);
    soundViewAnims.push(heightAnim);
  }
}

function setSound(values, reset = false) {
  if (activeGenre) return;
  let edited = false;
  for (const [key, input] of Object.entries(values)) {
    if (soundInput(key).disabled) continue;
    const value = snapTo(input, PARAMS[key]);
    if (value === soundPosition(key) && !(reset && (hasLegacy(key) || hasFine(key)))) continue;
    edited = true;
    if (Object.hasOwn(FINE_PARAMS, key)) {
      fineTuning[key] = value;
      continue;
    }
    P[key] = value;
    store.set('param_' + key, value);
    for (const k of LEGACY_KEYS[key]) delete legacy[k];
    for (const k of FINE_GROUPS[key]) delete fineTuning[k];
  }
  if (!edited) return;
  store.set('legacy_params', legacy);
  store.set('fine_tuning', fineTuning);
  refreshSound();
  paint(); changed();
}

function rangeMarkup(key, className, vertical = false, ariaLabel = '') {
  const { min, max, step } = PARAMS[key];
  return `<input id="sound-${key}" data-sound="${key}" class="${className}" type="range"
    min="${min}" max="${max}" step="${step}"${vertical ? ' aria-orientation="vertical"' : ''}${ariaLabel ? ` aria-label="${ariaLabel}"` : ''}>`;
}

function scaleMarks(mark) {
  return Array.from({ length: 21 }, (_, i) => mark(i * 5, i % 5 === 0)).join('');
}

function xyMarkup(x, y, title = '') {
  const fine = Boolean(title);
  const bipolar = !fine && PARAMS[x].min < 0;
  const xLabel = fine
    ? `<label class="axis-label fine-axis" data-axis="x" for="sound-${x}">${PARAMS[x].name}</label>`
    : `<label class="axis-label axis-x" for="sound-${x}">${PARAMS[x].name}</label>`;
  const yLabel = fine
    ? `<label class="axis-label fine-axis" data-axis="y" for="sound-${y}">${PARAMS[y].name}</label>`
    : `<label class="axis-label axis-y" for="sound-${y}">${PARAMS[y].name}</label>`;
  const xRange = rangeMarkup(x, 'sr-only axis-input', false, fine ? PARAMS[x].name : '');
  const yRange = rangeMarkup(y, 'sr-only axis-input', true, fine ? PARAMS[y].name : '');
  const marks = scaleMarks((p, major) => {
    const length = major ? 2.2 : 1.05;
    return `M${p} 0v${length}M${p} 100v-${length}M0 ${p}h${length}M100 ${p}h-${length}`;
  });
  const groupLabel = fine ? `${title}：横轴${PARAMS[x].name}，纵轴${PARAMS[y].name}` : `${PARAMS[x].name}与${PARAMS[y].name}`;
  return `<div class="xy-control" role="group" aria-label="${groupLabel}">
    ${fine ? '' : (bipolar ? yLabel + xLabel : xLabel + yLabel)}
    <div class="xy-field" data-x="${x}" data-y="${y}">
      ${fine ? xLabel + yLabel : ''}
      <div class="xy-scale">
      <svg class="xy-grid" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        <defs><pattern id="xy-dots-${x}" width="5" height="5" x="-2.5" y="-2.5" patternUnits="userSpaceOnUse">
          <circle cx="2.5" cy="2.5" r=".24"/>
        </pattern></defs>
        <rect width="100" height="100" fill="url(#xy-dots-${x})"/>
        <path class="scale-marks" d="${marks}"/>
      </svg>
      <span class="xy-guides" aria-hidden="true"></span>
      <div class="xy-point" aria-hidden="true"><i></i></div>
      ${bipolar ? yRange + xRange : xRange + yRange}
      <output class="sound-tip xy-tip" aria-hidden="true"></output>
    </div></div>
  </div>`;
}

function bindXY(field) {
  const { x, y } = field.dataset, scale = $('.xy-scale', field), point = $('.xy-point', field);
  let drag = null;
  const at = (key, fraction) => PARAMS[key].min + clamp(fraction, 0, 1) * (PARAMS[key].max - PARAMS[key].min);
  const move = e => {
    if (drag?.id !== e.pointerId) return;
    const r = scale.getBoundingClientRect();
    setSound({ [x]: at(x, (e.clientX - drag.dx - r.left) / r.width),
      [y]: at(y, (r.bottom - e.clientY + drag.dy) / r.height) });
  };
  field.addEventListener('pointerdown', e => {
    if (activeGenre || e.button !== 0 || drag || e.target.closest('label')) return;
    const hit = point.contains(e.target), r = point.getBoundingClientRect();
    drag = { id: e.pointerId, dx: hit ? e.clientX - r.left - r.width / 2 : 0,
      dy: hit ? e.clientY - r.top - r.height / 2 : 0 };
    field.setPointerCapture(e.pointerId);
    field.classList.add('is-dragging');
    soundInput(x).focus({ preventScroll: true });
    field.classList.add('is-pointer-focused');
    if (!hit) move(e);
    e.preventDefault();
  });
  field.addEventListener('pointermove', move);
  field.addEventListener('lostpointercapture', () => { drag = null; field.classList.remove('is-dragging'); });
  const endPointerFocus = () => field.classList.remove('is-pointer-focused');
  field.addEventListener('keydown', endPointerFocus);
  field.addEventListener('focusout', endPointerFocus);
  field.addEventListener('dblclick', e => {
    if (!activeGenre && !e.target.closest('label')) setSound({ [x]: PARAMS[x].def, [y]: PARAMS[y].def }, true);
  });
}

function buildRacks() {
  const root = $('#racks');
  root.innerHTML = `<section class="rack" data-rack="sound" data-view="${soundView}" aria-labelledby="sound-title">
    <div class="rack-head"><h2 class="rack-title" id="sound-title">声音处理</h2><span class="spacer"></span>
      <button class="key key-labeled eq-trigger" id="btn-vocal-eq" type="button" title="人声 EQ（五段均衡）" aria-haspopup="dialog" data-active="false"><svg class="i" aria-hidden="true"><use href="#i-eq"/></svg><span>人声 EQ</span></button>
      <button class="key" type="button" data-help="sound" title="声音处理说明" aria-label="声音处理说明" aria-haspopup="dialog"><svg class="i"><use href="#i-help"/></svg></button>
      <div class="sound-views" role="group" aria-label="调节视图">
        <span class="sound-view-glider" aria-hidden="true"></span>
        <button class="key key-labeled" type="button" data-sound-view="basic" aria-controls="sound-basic" aria-pressed="true">简洁</button>
        <button class="key key-labeled" type="button" data-sound-view="fine" aria-controls="sound-fine" aria-pressed="false">精细</button>
      </div>
    </div>
    <div class="rack-body">
      <div class="sound-stage" id="sound-stage">
        <div class="sound-views-stack" id="sound-views-stack">
          <div class="sound-controls" id="sound-basic">${xyMarkup('correction', 'beauty')}${xyMarkup('ratio', 'fusion')}</div>
          <div class="sound-controls fine-controls" id="sound-fine" hidden>
            ${FINE_PANELS.map(group => `<div class="fine-quadrants">${group.map(([title, x, y]) => xyMarkup(x, y, title)).join('')}</div>`).join('')}
          </div>
        </div>
        <div class="genre-panel" id="genre-panel" role="region" aria-labelledby="genre-panel-title" aria-hidden="true" inert>
          <div class="genre-card" id="genre-card">
            <h3 class="genre-panel-title" id="genre-panel-title"></h3>
            <p class="genre-panel-desc" id="genre-panel-desc"></p>
            <button class="key key-labeled" id="genre-unlock" type="button">切回手动调节</button>
          </div>
        </div>
      </div>
      <div class="mix-row"><label class="axis-label" for="sound-mixdown">母带密度</label>
        <div class="mix-fader">
          ${rangeMarkup('mixdown', 'mix-range')}
          <svg class="mix-marks" viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true">
            <path class="scale-marks" d="${scaleMarks((p, major) => `M${p} 0v${major ? 7 : 4}`)}"/>
          </svg>
          <output class="sound-tip mix-tip" aria-hidden="true"></output>
        </div>
      </div>
    </div></section>`;
  $$('.xy-field', root).forEach(bindXY);
  $$('[data-sound]', root).forEach(input => input.addEventListener('input', () => {
    setSound({ [input.dataset.sound]: input.valueAsNumber });
  }));
  const mix = soundInput('mixdown'), fader = mix.parentElement;
  mix.addEventListener('pointermove', e => {
    const r = mix.getBoundingClientRect(), half = $('.mix-marks', fader).getBoundingClientRect().left - r.left;
    const center = r.left + half + (r.width - 2 * half) * soundFraction('mixdown');
    fader.classList.toggle('is-over-thumb', Math.abs(e.clientX - center) <= half);
  });
  mix.addEventListener('pointerleave', () => fader.classList.remove('is-over-thumb'));
  mix.addEventListener('dblclick', () => { if (!activeGenre) setSound({ mixdown: PARAMS.mixdown.def }, true); });
  $$('[data-sound-view]', root).forEach(button => button.addEventListener('click', () => showSoundView(button.dataset.soundView)));
  $('#genre-unlock', root).addEventListener('click', () => setActiveGenre(''));
  $('#btn-vocal-eq', root).addEventListener('click', e => {
    renderVocalEq();
    openModal($('#eq-modal'), e.currentTarget);
  });
  $('[data-help]', root).addEventListener('click', e => toggleHelp(e.currentTarget));
}

function syncVocalEqButton() {
  const btn = $('#btn-vocal-eq');
  if (!btn) return;
  const active = hasVocalEq();
  btn.dataset.active = String(active);
  if (active) {
    const parts = VOCAL_EQ_BANDS
      .filter(b => Math.abs(vocalEq[b.key]) >= 0.05)
      .map(b => `${b.name} ${vocalEq[b.key] > 0 ? '+' : ''}${vocalEq[b.key].toFixed(1)}dB`);
    btn.title = `人声 EQ · ${parts.join(' / ')}`;
  } else {
    btn.title = '人声 EQ（五段均衡）';
  }
}

function paint() {
  const locked = Boolean(activeGenre);
  const rack = $('[data-rack="sound"]');
  rack.dataset.view = soundView;
  rack.classList.toggle('is-genre-locked', locked);
  syncVocalEqButton();
  const stack = $('#sound-views-stack');
  stack.inert = locked;
  const panel = $('#genre-panel');
  panel.inert = !locked;
  panel.setAttribute('aria-hidden', String(!locked));
  if (locked) {
    $('#genre-panel-title').textContent = `曲风 · ${activeGenre}`;
    $('#genre-panel-desc').textContent = GENRE_PRESETS[activeGenre]?.summary ?? '';
  }
  $('#sound-basic').hidden = soundView !== 'basic';
  $('#sound-fine').hidden = soundView !== 'fine';
  $$('[data-sound-view]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.soundView === soundView)));
  for (const key of Object.keys(PARAMS)) {
    const input = soundInput(key);
    input.value = soundPosition(key);
    input.disabled = locked;
    input.setAttribute('aria-valuetext', locked ? `${activeGenre}预设控制` : soundValue(key));
    $(`label[for="${input.id}"]`).classList.toggle('is-disabled', input.disabled);
  }
  for (const field of $$('.xy-field')) {
    const { x, y } = field.dataset;
    field.style.setProperty('--x', `${100 * soundFraction(x)}%`);
    field.style.setProperty('--y', `${100 * (1 - soundFraction(y))}%`);
    field.classList.toggle('is-preset-locked', locked);
    field.classList.toggle('is-tip-below', soundFraction(y) > .82);
    const fine = Object.hasOwn(FINE_PARAMS, x);
    $('.xy-tip', field).textContent = fine
      ? `${PARAMS[x].name} ${soundValue(x)}\n${PARAMS[y].name} ${soundValue(y)}`
      : `↔ ${soundValue(x)}  ↕ ${soundValue(y)}`;
  }
  const fader = soundInput('mixdown').parentElement;
  fader.style.setProperty('--fill', `${100 * soundFraction('mixdown')}%`);
  $('.mix-tip', fader).textContent = soundValue('mixdown');
  renderGenrePresets();
}

/* 参数变化：已有成品时交给后台更新草稿 */
function changed() {
  if (state.ready && !run.busy && switchOn($('#live-preview'))) bridge?.draft(params());
}

/* ═══ 预设：9 槽保存手动参数；曲风预设启用独立专业配方并锁定手动面板 ═══ */
const PRESET_ARM_MS = 4000;
let presets = store.get('presets', {}), armed = null, armTimer = 0;
const GENRE_PRESETS = {
  '抒情流行': { summary: '自然修音，温暖长尾' },
  '主流流行': { summary: '稳定音准，人声靠前' },
  '民谣': { summary: '温暖声体，短混响' },
  '摇滚': { summary: '厚实有冲劲，伴奏让位' },
  'R&B': { summary: '保留转音，空间宽润' },
  '中国风': { summary: '清透音色，悠长回声' },
  '舞曲': { summary: '修音紧致，人声突出' },
  '说唱': { summary: '对齐节奏，保留原音高' },
};
let activeGenre = store.get('active_genre', '');
if (!Object.hasOwn(GENRE_PRESETS, activeGenre)) activeGenre = '';
const presetSnapshot = () => ({ savedAt: Date.now(), params: { ...P }, legacy: { ...legacy }, fineTuning: { ...fineTuning }, vocalEq: { ...vocalEq } });
function setActiveGenre(genre, silent = false) {
  const next = Object.hasOwn(GENRE_PRESETS, genre) ? genre : '';
  if (next === activeGenre) return;
  const prev = activeGenre;
  const focusInPanel = $('#genre-panel')?.contains(document.activeElement);
  const focusInManual = $('#sound-views-stack')?.contains(document.activeElement)
    || $('.mix-row')?.contains(document.activeElement);
  activeGenre = next;
  store.set('active_genre', activeGenre);
  paint();
  changed();
  if (prev && next && !reducedMotion()) {
    genreCardAnim?.cancel();
    genreCardAnim = $('#genre-card')?.animate(
      [{ opacity: 0.72 }, { opacity: 1 }],
      { duration: motionMs('--dur', 160), easing: EASE },
    ) || null;
  }
  if (!next && focusInPanel) {
    $(`button[data-sound-view="${soundView}"]`)?.focus({ preventScroll: true });
  } else if (next && focusInManual) {
    $('#genre-unlock')?.focus({ preventScroll: true });
  }
  if (!silent) announce(activeGenre ? `已启用${activeGenre}独立曲风配方，手动面板已禁用` : '已切回手动调节模式');
}
function buildPresets() {
  const root = $('#presets');
  for (let n = 1; n <= 9; n++) {
    const pad = document.createElement('button'); pad.type = 'button'; pad.className = 'pad'; pad.dataset.slot = n;
    pad.addEventListener('click', () => presetClick(n));
    pad.addEventListener('contextmenu', e => { e.preventDefault(); presetArm(n); });
    root.appendChild(pad);
  }
  renderPresets();
}
function renderPresets() {
  $$('.pad').forEach(pad => {
    const n = +pad.dataset.slot, saved = !!presets[n], isArmed = armed === n;
    pad.dataset.saved = saved; pad.dataset.armed = isArmed;
    pad.innerHTML = isArmed ? '<svg class="i"><use href="#i-close"/></svg>' : String(n);
    pad.setAttribute('aria-label', isArmed ? `预设 ${n} 待确认：再右键删除，左键用当前参数覆盖`
      : `预设 ${n}：${saved ? '已保存，左键应用，右键删除或覆盖' : '空，左键保存当前参数'}`);
  });
}
function disarm() { clearTimeout(armTimer); armed = null; renderPresets(); }
function flashPad(n) { const pad = $(`.pad[data-slot="${n}"]`); pad.classList.remove('flash'); void pad.offsetWidth; pad.classList.add('flash'); }
async function syncPresetSlots(op = 'list', slot = 0, value = null) {
  if (!bridge) return false;
  const reply = JSON.parse(await call('presetSlots', op, slot, JSON.stringify(value)));
  if (!reply.ok) { announce(reply.error); return false; }
  presets = reply.data; renderPresets(); return true;
}
async function savePreset(n) {
  if (activeGenre) { announce('曲风预设模式下无法保存到手动预设槽，请先切回手动调节'); return; }
  const value = presetSnapshot();
  if (bridge) { if (!await syncPresetSlots('save', n, value)) return; }
  else { presets[n] = value; store.set('presets', presets); } flashPad(n); announce(`已保存预设 ${n}`);
}
function presetClick(n) {
  if (armed === n) { disarm(); savePreset(n); renderPresets(); return; }
  disarm();
  if (!presets[n]) { savePreset(n); renderPresets(); return; }
  activeGenre = ''; store.set('active_genre', '');
  applyPreset(presets[n]); flashPad(n); announce(`已应用手动预设 ${n}`);
}
function applyPreset(p) {
  activeGenre = ''; store.set('active_genre', '');
  const old = { ...p.params, ...p.switches };
  legacy = { ...(p.legacy ?? Object.fromEntries(legacyKeys.filter(k => k in old).map(k => [k, old[k]]))) };
  store.set('legacy_params', legacy);
  for (const [k, d] of Object.entries(BASIC_PARAMS)) {
    P[k] = snapTo(p.params[k] ?? d.def, d);
    store.set('param_' + k, P[k]);
  }
  fineTuning = { ...p.fineTuning };
  store.set('fine_tuning', fineTuning);
  vocalEq = sanitizeVocalEq(p.vocalEq || {});
  store.set('vocal_eq', vocalEq);
  renderVocalEq();
  paint(); changed();
  refreshSound();
}
async function presetArm(n) {
  if (!presets[n]) return;
  if (armed === n) {
    if (bridge) { if (!await syncPresetSlots('delete', n)) return; }
    else { delete presets[n]; store.set('presets', presets); }
    disarm(); announce(`已删除预设 ${n}`); return; }
  disarm(); armed = n; renderPresets(); armTimer = setTimeout(disarm, PRESET_ARM_MS);
}

function renderGenrePresets() {
  $$('#genre-list .menu-item').forEach(item => item.setAttribute('aria-pressed', String(item.dataset.genre === activeGenre)));
  const btn = $('#genre-button'), label = $('#genre-button-label');
  if (btn) btn.dataset.active = String(Boolean(activeGenre));
  if (label) label.textContent = activeGenre ? `曲风 · ${activeGenre}` : '曲风';
  const manual = $('#genre-manual');
  if (manual) manual.disabled = !activeGenre;
}
function bindGenrePresets() {
  const menu = $('#genre-menu'), button = $('#genre-button');
  for (const [genre, info] of Object.entries(GENRE_PRESETS)) {
    const item = document.createElement('button');
    item.type = 'button'; item.className = 'menu-item'; item.dataset.genre = genre;
    item.innerHTML = `<strong class="genre-name">${genre}</strong><span class="genre-summary">${info.summary}</span>
      <svg class="i genre-check" aria-hidden="true"><use href="#i-check"/></svg>`;
    item.addEventListener('click', () => {
      disarm();
      setActiveGenre(activeGenre === genre ? '' : genre);
      menu.hidePopover();
      button.focus();
    });
    $('#genre-list').appendChild(item);
  }
  menu.addEventListener('toggle', event => {
    const open = event.newState === 'open';
    button.setAttribute('aria-expanded', String(open));
    if (open) ($('[aria-pressed="true"]', menu) || $('.menu-item', menu)).focus();
  });
  menu.addEventListener('keydown', event => {
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -2, ArrowDown: 2 }[event.key];
    const items = $$('#genre-list .menu-item');
    const index = items.indexOf(document.activeElement);
    if (!step || index < 0) return;
    event.preventDefault();
    items[clamp(index + step, 0, items.length - 1)].focus();
  });
  $('#genre-manual').addEventListener('click', () => {
    disarm(); setActiveGenre(''); menu.hidePopover(); button.focus();
  });
  renderGenrePresets();
}

/* ═══ 输入文件与输出目录 ═══ */
const inputs = { song: '', dry: '', lyrics: '' };
const inputLabels = { song: '原曲', dry: '演唱干音', lyrics: '原唱 LRC 歌词（可选）' };
const inputPlaceholders = { song: '原曲', dry: '干音', lyrics: 'LRC' };
function setChip(kind, name) {
  const chip = $(`.chip[data-kind="${kind}"]`), label = inputLabels[kind];
  chip.dataset.filled = !!name; $('.mq', chip).textContent = name || inputPlaceholders[kind];
  chip.setAttribute('aria-label', `${label}：${name || '未选择'}`); chip.title = name ? `${label}：${name}` : `${label}（可拖入）`;
  if (kind === 'lyrics') $('#clear-lyrics').hidden = !name;
}
async function chooseInput(kind, path) {
  if (run.busy) return;
  const res = path === undefined ? await call('pickAudio', kind) : await call('setInput', kind, path);
  if (!res) return;
  const { path: full, name, cleared_lyrics } = JSON.parse(res);
  if (kind === 'dry') {
    const option = $('#dry-has-backing');
    if (inputs.dry !== full) option.setAttribute('aria-checked', 'false');
    option.disabled = false;
  }
  inputs[kind] = full; setChip(kind, name); resetResult();
  if (cleared_lyrics || (kind === 'lyrics' && !full)) {
    inputs.lyrics = ''; setChip('lyrics', ''); announce('已移除 LRC 歌词');
    if (kind === 'lyrics') $('#in-lyrics').focus();
  }
}
function setOutput(path) {
  store.set('output', path);
  const card = $('#out-card'); card.dataset.filled = !!path;
  $('#out-path bdi').textContent = path || '选择输出目录';
  card.setAttribute('aria-label', `输出目录：${path || '未选择'}`);
}
/* 文件名超出时悬停往返滚动，两端各停一拍 */
function bindMarquee(chip) {
  let anim = null;
  chip.addEventListener('pointerenter', () => {
    const mq = $('.mq', chip), span = mq.scrollWidth - $('.chip-name', chip).clientWidth;
    if (span <= 2 || RM.matches) return;
    anim = mq.animate([{ transform: 'none', offset: 0 }, { transform: 'none', offset: .15 },
      { transform: `translateX(${-span}px)`, offset: .85 }, { transform: `translateX(${-span}px)`, offset: 1 }],
    { duration: Math.max(1600, span * 12) * 1.4, iterations: Infinity, direction: 'alternate', easing: 'ease-in-out' });
  });
  chip.addEventListener('pointerleave', () => { anim?.cancel(); anim = null; });
}

/* ═══ 主按钮：按钮即进度条；处理中变停止；6 个阶段刻度嵌在底边 ═══ */
const run = { busy: false, cancelling: false, settling: false, stage: -1, frac: -1, label: '', last: 0, shown: 0, started: 0 };
function goContent(icon, label, meta = '') {
  $$('.go-layer').forEach(layer => {
    $('use', layer).setAttribute('href', icon); $('.go-label', layer).textContent = label; $('.go-meta', layer).textContent = meta;
  });
}
function notches(stage, kind = 'run') {
  $$('#go-notches i').forEach((n, i) => {
    n.className = kind === 'done' || i < stage ? 'done' : i === stage ? (kind === 'error' ? 'error' : 'active') : '';
  });
}
function setBusy(on) {
  run.busy = on; const go = $('#go');
  go.classList.toggle('running', on); go.classList.remove('settled');
  for (const el of [$('#racks'), $('#preset-tools'), $('#out-card'), ...$$('.chip, .dry-option, .lyrics-remove')]) el.inert = on;
  $('#racks').classList.toggle('is-locked', on);
  if (on) {
    $('#genre-menu').hidePopover();
    Object.assign(run, { cancelling: false, stage: 0, frac: -1, label: '准备处理', last: performance.now(), shown: 0, started: performance.now() });
    go.style.setProperty('--p', 0); notches(0); goContent('#i-stop', '停止'); go.setAttribute('aria-label', '停止处理');
    fx(true); requestAnimationFrame(progressFrame);
  } else {
    go.disabled = false; go.style.setProperty('--p', 0); goContent('#i-play', 'VOX!'); go.setAttribute('aria-label', '生成成品');
    fx(false);
  }
}
function progressFrame(now) {
  if (!run.busy) return;
  const real = (run.stage + Math.max(0, run.frac)) / 6;
  // 长时间无新进度时缓慢逼近当前阶段上界，让进度保持可见的推进
  if (run.frac < 0 && now - run.last > 700) run.shown += ((run.stage + .92) / 6 - run.shown) * .004;
  run.shown = Math.max(run.shown, real);
  $('#go').style.setProperty('--p', run.shown.toFixed(4));
  if (!run.cancelling) goContent('#i-stop', '停止', `${run.stage + 1}/6 · ${run.label} · ${Math.round((now - run.started) / 1000)} s`);
  requestAnimationFrame(progressFrame);
}
async function onGo() {
  const go = $('#go');
  if (run.settling) return;
  if (run.busy) {
    if (!run.cancelling) { run.cancelling = true; go.disabled = true; goContent('#i-stop', '停止中…', run.label); bridge.cancel(); }
    return;
  }
  const missing = !inputs.song ? $('#in-song') : !inputs.dry ? $('#in-dry') : null;
  if (missing) { markNeed(missing); return; }
  const out = store.get('output', '');
  if (!out || !(await call('folderExists', out))) { markNeed($('#out-card')); return; }
  if (await call('process', { ...params(), ...saveOptions(), output: out })) setBusy(true);
}
function onStage(index, frac, label) {
  if (!run.busy) return;
  if (index !== run.stage) run.frac = -1;
  run.stage = index; run.frac = frac; run.label = label; run.last = performance.now(); notches(index);
}
function onFinished(json) {
  const data = JSON.parse(json), go = $('#go');
  run.busy = false; run.settling = true; go.classList.add('settled');
  go.style.setProperty('--p', 1); notches(6, 'done'); go.disabled = true;
  const lyricsFallback = data.lyrics?.status === 'fallback';
  goContent('#i-check', `V${data.report.version}`, lyricsFallback ? '已保存 · LRC 未采用' : '已保存');
  announce(`已生成并保存 ${data.report.name}${lyricsFallback ? '。' + data.lyrics.detail : ''}`);
  versions = data.versions; current = data.report.version;
  state.ready = true; renderVersions(); renderReport(data.report, 'reveal');
  // 完成后停顿一拍再复位，防止连点误触
  setTimeout(() => { run.settling = false; go.classList.remove('settled'); setBusy(false); }, 1300);
  for (const el of [$('#racks'), $('#preset-tools'), $('#out-card'), ...$$('.chip, .dry-option, .lyrics-remove')]) el.inert = false;
  fx(false);
}
function onFailed(json) {
  const { message, detail } = JSON.parse(json);
  if (run.busy) {
    const cancelled = run.cancelling;
    notches(run.stage, 'error'); setBusy(false);
    if (cancelled) { announce(message); return; }
  }
  showError(message, detail);
}

/* ═══ 播放器 ═══ */
const state = { ready: false, pos: 0, dur: 0, playing: false, sel: 2, delta: false, seeking: false };
let versions = [], current = null, wave = null;
const SRC_NAMES = ['修音前', '草稿', '成品'];

function resetResult() {
  state.ready = false; versions = []; current = null; wave = null;
  $('#player').dataset.cache = 'empty'; renderPlayer(); renderVersions(); renderReport(null, 'none'); drawWave();
}
function renderPlayer() {
  const player = $('#player'), ready = state.ready && !!wave;
  player.dataset.ready = ready; player.dataset.playing = state.playing && ready;
  for (const id of ['#p-start', '#p-play', '#p-equal-loudness', '#seek']) $(id).disabled = !ready;
  $('#p-play').setAttribute('aria-label', state.playing ? '暂停' : '播放');
  $$('.src[data-src]').forEach(b => {
    b.disabled = !ready || (+b.dataset.src === 1 && !switchOn($('#live-preview')));
    b.setAttribute('aria-pressed', String(!b.disabled && +b.dataset.src === state.sel));
  });
  $('#p-ver-btn').disabled = !ready || versions.length < 2;
  $('#p-ver').textContent = current ? `V${current}` : '';
  const delta = $('#p-delta'); delta.disabled = !ready || state.sel === 0;
  delta.setAttribute('aria-pressed', String(ready && state.delta));
  $('#p-src').textContent = ready ? (state.sel === 2 ? `成品 V${current}` : SRC_NAMES[state.sel]) + (state.delta ? ' · Δ' : '') : '未生成';
  $('#p-total').textContent = ` / ${clock(state.dur)}`;
  if (!state.seeking) setHead(state.pos);
  moveGlider($('#p-sources'), $('.src[aria-pressed="true"]'), '.src-glider');
}
function setHead(pos) {
  const track = $('#track'), x = state.dur ? pos / state.dur * track.clientWidth : 0;
  $('#playhead').style.transform = `translateX(${Math.round(x)}px)`;
  $('#p-time').textContent = clock(pos, true);
  if (!state.seeking) { const seek = $('#seek'); seek.max = state.dur || 1; seek.value = pos; }
  drawWave(pos);
  if (!$('#pane-report').hidden && !state.playing) drawLiveMonitor(pos);
}
function onPlayerState(json) {
  const s = JSON.parse(json), durChanged = Math.abs(s.dur - state.dur) > .01;
  Object.assign(state, { pos: s.pos, dur: s.dur, playing: s.playing, sel: s.sel, delta: s.delta });
  liveMonitor.syncPos = s.pos;
  liveMonitor.syncAt = performance.now();
  if ('spec' in s) ingestLiveSpec(s.spec, !s.playing);
  const meter = $$('#p-meter i');
  s.levels.forEach((l, i) => meter[i].style.setProperty('--l', clamp((20 * Math.log10(Math.max(l, 1e-6)) + 48) / 48, 0, 1)));
  if (durChanged) buildRuler();
  renderPlayer();
  syncLiveLoop();
  if (!$('#pane-report').hidden && !state.playing) drawLiveMonitor(s.pos);
}
/* 当前音源的单层波形：峰值定轮廓，均方根决定填充的深浅。 */
function drawWave(pos = state.pos) {
  const canvas = $('#wave'), dpr = devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const g = canvas.getContext('2d'); g.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.documentElement), mid = h / 2;
  g.fillStyle = css.getPropertyValue('--line'); g.fillRect(0, Math.floor(mid), w, 1);
  const track = wave?.tracks[state.sel]; if (!track) return;
  const bins = track.rms.length, head = state.dur ? pos / state.dur * w : 0, half = mid - 3 * dpr;
  const played = css.getPropertyValue('--accent'), rest = css.getPropertyValue('--wave');
  g.fillStyle = head > 0 ? played : rest;
  for (let x = 0; x < w; x++) {
    if (x === Math.ceil(head)) g.fillStyle = rest;
    const i0 = Math.floor(x / w * bins), i1 = Math.max(i0 + 1, Math.floor((x + 1) / w * bins));
    let peak = 0, power = 0, frames = 0;
    for (let i = i0; i < i1; i++) {
      peak = Math.max(peak, track.peak[i]);
      const n = Math.floor((i + 1) * wave.frames / bins) - Math.floor(i * wave.frames / bins);
      power += n * track.rms[i] ** 2;
      frames += n;
    }
    if (!peak) continue;
    const rms = Math.sqrt(power / frames);
    g.globalAlpha = .5 + .5 * Math.min(1, rms / peak);
    g.fillRect(x, mid - peak * half, 1, Math.max(1, peak * half * 2));
  }
  g.globalAlpha = 1;
}
function onWaveform(json) {
  const data = JSON.parse(json);
  wave = data.tracks ? data : null;
  if (wave) { state.dur = data.duration; state.sel = data.sel; buildRuler(); }
  renderPlayer();
}
function onWaveSegment(json) {
  const seg = JSON.parse(json), tr = wave?.tracks[seg.index]; if (!tr) return;
  seg.peak.forEach((v, i) => { tr.peak[seg.first + i] = v; tr.rms[seg.first + i] = seg.rms[i]; });
  if (seg.index === state.sel) drawWave();
}
/* 时间尺：主刻度间距约 85px，主刻度间 4 个小刻度 */
function buildRuler() {
  const ruler = $('#ruler'), w = ruler.clientWidth; ruler.textContent = '';
  if (!state.dur || !w) return;
  const step = [1, 2, 5, 10, 15, 30, 60, 120, 300].find(s => s / state.dur * w >= 85) || 600;
  const frag = document.createDocumentFragment();
  for (let s = 0; s <= state.dur + 1e-6; s += step / 4) {
    const x = s / state.dur * w, major = Math.abs(s / step - Math.round(s / step)) < 1e-6;
    const tick = document.createElement('i'); tick.style.left = `${x}px`; if (major) tick.className = 'major'; frag.appendChild(tick);
    if (major) {
      const label = document.createElement('span'); label.textContent = clock(s); label.style.left = `${x}px`;
      if (x > w - 44) label.className = 'end'; frag.appendChild(label);
    }
  }
  ruler.appendChild(frag);
}
function moveGlider(group, target, selector) {
  const glider = $(selector, group);
  group.dataset.active = !!target;
  if (!target) return;
  const to = { left: `${Math.round(target.offsetLeft)}px`, width: `${Math.round(target.offsetWidth)}px` };
  if (glider.style.left === to.left && glider.style.width === to.width) return;
  const first = !glider.style.width || RM.matches;
  if (!first) glider.animate([{ left: glider.style.left, width: glider.style.width }, to], { duration: 200, easing: EASE });
  Object.assign(glider.style, to);
}

/* 版本菜单：成品 V1…Vn，切换后试听与报告同步 */
function renderVersions() {
  const menu = $('#ver-menu'); menu.textContent = '';
  for (const v of [...versions].reverse()) {
    const item = document.createElement('button'); item.type = 'button'; item.className = 'menu-item'; item.setAttribute('role', 'option');
    item.setAttribute('aria-selected', String(v.n === current));
    item.innerHTML = `<b>V${v.n}</b><span></span>`; $('span', item).textContent = v.name; item.title = v.path;
    item.addEventListener('click', () => { menu.hidePopover(); bridge.selectVersion(v.n); bridge.select(2); });
    menu.appendChild(item);
  }
  renderPlayer();
}
function bindVersionMenu() {
  const menu = $('#ver-menu'), btn = $('#p-ver-btn');
  menu.addEventListener('beforetoggle', e => {
    btn.setAttribute('aria-expanded', String(e.newState === 'open'));
    if (e.newState !== 'open') return;
    const r = btn.getBoundingClientRect();
    menu.style.top = `${r.bottom + 6}px`; menu.style.left = `${Math.max(12, r.right - 260)}px`;
  });
  menu.addEventListener('toggle', e => { if (e.newState === 'open') ($('[aria-selected="true"]', menu) || $('.menu-item', menu))?.focus(); else if (menu.contains(document.activeElement) || document.activeElement === document.body) btn.focus(); });
  menu.addEventListener('keydown', e => {
    const items = $$('.menu-item', menu), i = items.indexOf(document.activeElement);
    const next = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: items.length - 1 }[e.key];
    if (next === undefined) return;
    items[clamp(next, 0, items.length - 1)]?.focus(); e.preventDefault();
  });
}
function onVersionLoaded(json) {
  const r = JSON.parse(json); current = r.version; renderVersions(); renderReport(r, 'morph');
}
function onDraftState(json) {
  const s = JSON.parse(json), player = $('#player');
  if (!switchOn($('#live-preview')) && s.state !== 'empty') return;
  player.dataset.cache = s.state;
  const vstError = s.state === 'error' && s.detail?.startsWith('VST3 · ');
  $('.src[data-src="1"]').title = vstError ? s.detail : '草稿：当前参数在播放位置附近的局部近似';
  if (s.state === 'error') {
    if (vstError) {
      $('#vst-status').textContent = s.detail;
      announce(s.detail);
      return;
    }
    announce('草稿更新失败，可继续调整或重新生成成品');
    clearTimeout(player._flash); player._flash = setTimeout(() => { if (player.dataset.cache === 'error') player.dataset.cache = 'empty'; }, 1000);
  }
}

function bindPlayer() {
  $('#p-play').addEventListener('click', () => bridge.toggle());
  $('#p-start').addEventListener('click', () => bridge.seek(0));
  const equalLoudness = $('#p-equal-loudness');
  equalLoudness.addEventListener('click', () => {
    const enabled = !switchOn(equalLoudness);
    equalLoudness.setAttribute('aria-checked', String(enabled));
    bridge.setEqualLoudness(enabled);
  });
  $('#p-delta').addEventListener('click', () => bridge.setDelta(!state.delta));
  $$('.src[data-src]').forEach(b => b.addEventListener('click', () => bridge.select(+b.dataset.src)));
  const livePreview = $('#live-preview');
  livePreview.setAttribute('aria-checked', String(store.get('live_preview', true) !== false));
  livePreview.addEventListener('click', () => {
    const enabled = !switchOn(livePreview);
    livePreview.setAttribute('aria-checked', String(enabled));
    store.set('live_preview', enabled);
    bridge?.setLivePreview(enabled);
    if (enabled) changed();
    else onDraftState('{"state":"empty"}');
    renderPlayer();
  });
  const seek = $('#seek');
  seek.addEventListener('input', () => { state.seeking = true; setHead(+seek.value); });
  seek.addEventListener('change', () => {
    const t = +seek.value; state.seeking = false; state.pos = t; bridge.seek(t);
  });
  const track = $('#track'); let tip = null;
  track.addEventListener('pointermove', e => {
    if (!state.ready) return;
    tip ??= track.appendChild(Object.assign(document.createElement('span'), { className: 'hover-time' }));
    const x = clamp(e.clientX - track.getBoundingClientRect().left, 0, track.clientWidth);
    tip.textContent = clock(x / track.clientWidth * state.dur); tip.style.left = `${Math.min(x, track.clientWidth - 48)}px`;
  });
  track.addEventListener('pointerleave', () => { tip?.remove(); tip = null; });
  makeKnob($('#p-volume'), { min: 0, max: 100, step: 5, def: 100, fmt: pct }, 100, v => bridge.setVolume(v / 100));
  // 全局空格播放 / 暂停，保留开关和输入框自身的键盘操作。
  window.addEventListener('keydown', e => {
    if (e.code !== 'Space' || e.repeat || e.target.closest('input, textarea, [role="switch"], [role="checkbox"], [role="combobox"], .modal:not([hidden])')) return;
    if (!state.ready) return;
    e.preventDefault(); bridge.toggle();
  }, true);
  bindVersionMenu();
}

/* ═══ 实时修音监视器 & 战报导出：界面随播放实时呈现修正过程，静态长图仅在导出时生成 ═══ */
let shownReport = null, reportView = null, reportExporting = false;
const NOTE_NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const LIVE_SPEC_HZ = Array.from({ length: 24 }, (_, i) => 50 * (16000 / 50) ** (i / 23));
const liveMonitor = {
  span: store.get('live_span', 12) || 12,
  syncPos: 0,
  syncAt: 0,
  raf: 0,
  camLo: null,
  camHi: null,
  hoverTime: null,
  scrubbing: false,
  specBefore: null,
  specAfter: null,
  specLive: false,
  lastVoiced: null,
  lastVoicedAt: -99,
  pitchData: null,
  framesRendered: 0,
};

function midiToName(midi) {
  if (midi == null || !Number.isFinite(midi)) return '—';
  const n = Math.round(midi);
  return `${NOTE_NAMES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
}

function foldCents(diffSemitones) {
  const c = diffSemitones * 100;
  return ((c + 600) % 1200 + 1200) % 1200 - 600;
}

function preparePitchModel(r) {
  const p = r?.visual?.pitch;
  if (!p?.available) return null;
  let uniform = false, dt = 0.04, t0 = 0, times = null, ref = [], before = [], after = [];
  if (p.series?.after?.length) {
    uniform = true;
    dt = p.series.dt || 0.04;
    ref = p.series.reference || [];
    before = p.series.before || [];
    after = p.series.after || [];
  } else if (p.window?.times?.length) {
    times = p.window.times;
    t0 = p.window.start || 0;
    ref = p.window.reference || [];
    before = p.window.before || [];
    after = p.window.after || [];
  } else {
    return null;
  }
  const allVals = [...after, ...before, ...ref].filter(v => v != null && Number.isFinite(v)).sort((a, b) => a - b);
  const median = allVals.length ? allVals[Math.floor(allVals.length / 2)] : 62;
  return {
    uniform, dt, t0, times, ref, before, after, median,
    end: uniform ? (after.length - 1) * dt : (times[times.length - 1] ?? 0),
    sampleStart: p.window?.start ?? 0,
    sampleEnd: p.window?.end ?? 12,
  };
}

function interpAt(arr, i0, i1, frac) {
  const v0 = arr[i0], v1 = arr[i1];
  const ok0 = v0 != null && Number.isFinite(v0), ok1 = v1 != null && Number.isFinite(v1);
  if (ok0 && ok1 && Math.abs(v1 - v0) <= 2.5) return v0 + (v1 - v0) * frac;
  if (frac < 0.5 && ok0) return v0;
  if (frac >= 0.5 && ok1) return v1;
  return null;
}

function samplePitch(pm, t) {
  if (!pm || t < 0) return { ref: null, before: null, after: null };
  if (pm.uniform) {
    const f = (t - pm.t0) / pm.dt;
    if (f < -0.5 || f > pm.after.length - 0.5) return { ref: null, before: null, after: null };
    const i0 = clamp(Math.floor(f), 0, pm.after.length - 1);
    const i1 = clamp(i0 + 1, 0, pm.after.length - 1);
    const frac = clamp(f - i0, 0, 1);
    return {
      ref: interpAt(pm.ref, i0, i1, frac),
      before: interpAt(pm.before, i0, i1, frac),
      after: interpAt(pm.after, i0, i1, frac),
    };
  }
  const ts = pm.times;
  if (!ts.length || t < ts[0] - 0.08 || t > ts[ts.length - 1] + 0.08) return { ref: null, before: null, after: null };
  let lo = 0, hi = ts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] < t) lo = mid + 1; else hi = mid;
  }
  const i1 = lo, i0 = Math.max(0, i1 - 1);
  const span = ts[i1] - ts[i0];
  if (span > 0.16) {
    const near = Math.abs(t - ts[i0]) <= Math.abs(ts[i1] - t) ? i0 : i1;
    if (Math.abs(t - ts[near]) > 0.08) return { ref: null, before: null, after: null };
    return { ref: pm.ref[near] ?? null, before: pm.before[near] ?? null, after: pm.after[near] ?? null };
  }
  const frac = span > 1e-6 ? clamp((t - ts[i0]) / span, 0, 1) : 0;
  return {
    ref: interpAt(pm.ref, i0, i1, frac),
    before: interpAt(pm.before, i0, i1, frac),
    after: interpAt(pm.after, i0, i1, frac),
  };
}

function ingestLiveSpec(spec, snap = false) {
  if (!spec || (!spec.before && !spec.after)) {
    if (!state.playing) liveMonitor.specLive = false;
    return;
  }
  liveMonitor.specLive = true;
  for (const [key, field] of [['before', 'specBefore'], ['after', 'specAfter']]) {
    const incoming = spec[key];
    if (!incoming) continue;
    if (!liveMonitor[field] || snap || RM.matches) {
      liveMonitor[field] = incoming.slice();
      continue;
    }
    const cur = liveMonitor[field];
    for (let i = 0; i < incoming.length; i++) {
      const target = incoming[i], prev = cur[i] ?? target;
      const rate = target > prev ? 0.48 : 0.2;
      cur[i] = prev + (target - prev) * rate;
    }
  }
}

function currentLivePos(now = performance.now()) {
  if (state.seeking) return +$('#seek').value || 0;
  if (state.playing && liveMonitor.syncAt > 0) {
    return clamp(liveMonitor.syncPos + (now - liveMonitor.syncAt) / 1000, 0, state.dur || 0);
  }
  return state.pos || 0;
}

function syncLiveLoop() {
  const shouldRun = !$('#pane-report').hidden && state.playing && !!shownReport;
  if (shouldRun && !liveMonitor.raf) {
    liveMonitor.raf = requestAnimationFrame(function step(now) {
      if ($('#pane-report').hidden || !state.playing || !shownReport) {
        liveMonitor.raf = 0;
        return;
      }
      drawLiveMonitor(currentLivePos(now));
      liveMonitor.raf = requestAnimationFrame(step);
    });
  } else if (!shouldRun && liveMonitor.raf) {
    cancelAnimationFrame(liveMonitor.raf);
    liveMonitor.raf = 0;
  }
}

function renderReport(r) {
  shownReport = r; reportView = r;
  liveMonitor.pitchData = preparePitchModel(r);
  liveMonitor.camLo = null; liveMonitor.camHi = null;
  liveMonitor.lastVoiced = null; liveMonitor.lastVoicedAt = -99;
  if (!r) { liveMonitor.specBefore = null; liveMonitor.specAfter = null; liveMonitor.specLive = false; }

  $('#rp-title').textContent = r ? `V${r.version} · ${r.name}` : '尚无成品';
  $('#rp-title').title = r ? r.name : '';
  $('#rp-reveal').disabled = !r;
  $('#rp-export').disabled = !r || reportExporting;
  $('#rp-detail-btn').disabled = !r;
  $('#rp-listen').disabled = !r?.visual?.pitch?.available;
  $('#rp-note').textContent = r?.note || '生成成品后，可查看处理记录并导出 1080×1440 声音改造战报。';
  $('#rp-feedback').textContent = '';

  for (const [selector, rows] of [['#rp-summary', r?.summary || []], ['#rp-params', r?.parameters || []]]) {
    const list = $(selector); list.textContent = '';
    for (const [key, value] of rows) {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = key; dd.textContent = value; list.append(dt, dd);
    }
  }

  const p = r?.visual?.pitch;
  $('#lv-median-summary').textContent = p?.available
    ? `${p.before_median.toFixed(1)} → ${p.after_median.toFixed(1)}¢`
    : (r ? '未启用' : '—');

  const bef = r?.before, out = r?.output;
  $('#lv-loudness-summary').textContent = (bef?.lufs != null && out?.lufs != null)
    ? `${bef.lufs.toFixed(1)} → ${out.lufs.toFixed(1)} LUFS`
    : (out?.lufs != null ? `${out.lufs.toFixed(1)} LUFS` : '—');

  syncLiveLoop();
  if (!$('#pane-report').hidden) drawLiveMonitor(currentLivePos());
}

function pitchWindowBounds(dur, pos, span) {
  const effSpan = Math.min(span, Math.max(4, dur || span));
  const start = dur > effSpan ? clamp(pos - effSpan * 0.38, 0, dur - effSpan) : 0;
  return { viewStart: start, viewEnd: start + effSpan, effSpan };
}

function drawLivePitch(pos, css) {
  const canvas = $('#lv-pitch'); if (!canvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = devicePixelRatio || 1;
  const W = Math.round(rect.width * dpr), H = Math.round(rect.height * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = rect.width, h = rect.height;
  g.clearRect(0, 0, w, h);

  const cText = css.getPropertyValue('--text').trim() || '#261e2a';
  const cMuted = css.getPropertyValue('--muted').trim() || '#655563';
  const cFaint = css.getPropertyValue('--faint').trim() || '#9a8b96';
  const cLine = css.getPropertyValue('--line').trim() || '#ecd1dc';
  const cBorder = css.getPropertyValue('--border').trim() || '#9b7184';
  const cAccent = css.getPropertyValue('--accent').trim() || '#b52f68';
  const cSurface = css.getPropertyValue('--surface').trim() || '#fff1f6';
  const fontMono = css.getPropertyValue('--mono').trim() || 'Consolas, monospace';

  if (!shownReport) {
    g.fillStyle = cMuted;
    g.font = '13px "Microsoft YaHei UI", sans-serif';
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('生成成品后，随播放实时查看音准拉回与字头节奏对齐轨迹', w / 2, h / 2);
    return;
  }

  const gutter = 42, padR = 10, rulerH = 18;
  const showTiming = h >= 135;
  const timingH = showTiming ? Math.min(34, Math.max(24, Math.round(h * 0.16))) : 0;
  const pitchTop = 8, pitchBot = h - rulerH - timingH - (showTiming ? 4 : 2);
  const plotW = Math.max(20, w - gutter - padR), plotH = Math.max(24, pitchBot - pitchTop);
  const dur = state.dur || shownReport.output?.seconds || 12;
  const { viewStart, viewEnd, effSpan } = pitchWindowBounds(dur, pos, liveMonitor.span);
  const xOf = t => gutter + ((t - viewStart) / effSpan) * plotW;

  // 左沟槽与底部时间栏底色
  g.fillStyle = cSurface;
  g.fillRect(0, 0, gutter, h);
  g.fillRect(gutter, h - rulerH, w - gutter, rulerH);
  g.fillStyle = cLine;
  g.fillRect(gutter, 0, 1, h);
  g.fillRect(gutter, h - rulerH, w - gutter, 1);

  const pm = liveMonitor.pitchData;
  // 计算当前可视窗口音域并平滑跟随
  let vMin = Infinity, vMax = -Infinity;
  if (pm) {
    if (pm.uniform) {
      const i0 = Math.max(0, Math.floor((viewStart - 0.5 - pm.t0) / pm.dt));
      const i1 = Math.min(pm.after.length - 1, Math.ceil((viewEnd + 0.5 - pm.t0) / pm.dt));
      for (let i = i0; i <= i1; i++) {
        for (const arr of [pm.ref, pm.before, pm.after]) {
          const v = arr[i];
          if (v != null && Number.isFinite(v)) { if (v < vMin) vMin = v; if (v > vMax) vMax = v; }
        }
      }
    } else {
      for (let i = 0; i < pm.times.length; i++) {
        const t = pm.times[i];
        if (t < viewStart - 0.5 || t > viewEnd + 0.5) continue;
        for (const arr of [pm.ref, pm.before, pm.after]) {
          const v = arr[i];
          if (v != null && Number.isFinite(v)) { if (v < vMin) vMin = v; if (v > vMax) vMax = v; }
        }
      }
    }
  }
  const centerTarget = Number.isFinite(vMin) ? (vMin + vMax) / 2 : (pm?.median ?? 62);
  const halfSpan = Math.max(7, Number.isFinite(vMin) ? (vMax - vMin) / 2 + 2.2 : 7.5);
  const targetLo = centerTarget - halfSpan, targetHi = centerTarget + halfSpan;
  if (liveMonitor.camLo == null || RM.matches || !state.playing) {
    liveMonitor.camLo = targetLo; liveMonitor.camHi = targetHi;
  } else {
    liveMonitor.camLo += (targetLo - liveMonitor.camLo) * 0.14;
    liveMonitor.camHi += (targetHi - liveMonitor.camHi) * 0.14;
  }
  const lo = liveMonitor.camLo, hi = liveMonitor.camHi;
  const yOf = m => pitchBot - ((m - lo) / Math.max(1, hi - lo)) * plotH;

  // 半音阶水平网格与音名刻度
  const noteStep = (hi - lo) > 20 ? 3 : (hi - lo) > 13 ? 2 : 1;
  const firstNote = Math.ceil(lo), lastNote = Math.floor(hi);
  g.font = `10.5px ${fontMono}`;
  g.textAlign = 'right'; g.textBaseline = 'middle';
  for (let n = firstNote; n <= lastNote; n++) {
    const yy = Math.round(yOf(n)) + 0.5;
    const isC = ((n % 12) + 12) % 12 === 0;
    const showLabel = (n - firstNote) % noteStep === 0 || isC;
    g.strokeStyle = cLine;
    g.globalAlpha = isC ? 0.95 : 0.45;
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(gutter + 1, yy); g.lineTo(w - padR, yy); g.stroke();
    g.globalAlpha = 1;
    if (showLabel && yy > pitchTop + 7 && yy < pitchBot - 7) {
      g.fillStyle = isC ? cText : cMuted;
      g.fillText(midiToName(n), gutter - 6, yy);
    }
  }

  // 时间竖向网格与底部刻度
  const tStep = effSpan <= 7 ? 1 : effSpan <= 15 ? 2 : 4;
  const firstTick = Math.ceil(viewStart / tStep) * tStep;
  g.textAlign = 'center'; g.textBaseline = 'middle';
  for (let t = firstTick; t <= viewEnd + 1e-6; t += tStep) {
    const xx = Math.round(xOf(t)) + 0.5;
    if (xx < gutter + 2 || xx > w - padR) continue;
    g.strokeStyle = cLine; g.globalAlpha = 0.55; g.lineWidth = 1;
    g.beginPath(); g.moveTo(xx, pitchTop); g.lineTo(xx, h - rulerH); g.stroke();
    g.globalAlpha = 1;
    if (xx > gutter + 22 && xx < w - 24) {
      g.fillStyle = cMuted;
      g.fillText(clock(t), xx, h - rulerH / 2);
    }
  }

  // 绘制音准曲线与拉回填充带
  g.save();
  g.beginPath(); g.rect(gutter + 1, pitchTop, plotW, plotH); g.clip();

  if (!pm) {
    g.fillStyle = cMuted;
    g.font = '12.5px "Microsoft YaHei UI", sans-serif';
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(shownReport.visual?.pitch?.reason || '此版本未包含逐帧音高曲线', gutter + plotW / 2, pitchTop + plotH / 2);
  } else {
    // 若仅有 12s 示例窗口且当前视窗未覆盖，给出轻提示引导点击「示例段」
    if (!pm.uniform && (viewEnd < pm.sampleStart || viewStart > pm.sampleEnd)) {
      g.fillStyle = cMuted;
      g.font = '12px "Microsoft YaHei UI", sans-serif';
      g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText(`旧版报告仅含 ${clock(pm.sampleStart)}–${clock(pm.sampleEnd)} 旋律曲线（点击上方「示例段」跳转查看，重新生成可查看全曲）`, gutter + plotW / 2, pitchTop + plotH / 2);
    }

    const pts = [];
    if (pm.uniform) {
      const i0 = Math.max(0, Math.floor((viewStart - pm.t0) / pm.dt) - 1);
      const i1 = Math.min(pm.after.length - 1, Math.ceil((viewEnd - pm.t0) / pm.dt) + 1);
      for (let i = i0; i <= i1; i++) {
        pts.push({ t: pm.t0 + i * pm.dt, ref: pm.ref[i], before: pm.before[i], after: pm.after[i] });
      }
    } else {
      for (let i = 0; i < pm.times.length; i++) {
        const t = pm.times[i];
        if (t >= viewStart - 0.2 && t <= viewEnd + 0.2) {
          pts.push({ t, ref: pm.ref[i], before: pm.before[i], after: pm.after[i] });
        }
      }
    }

    const maxGap = (pm.uniform ? pm.dt : 0.12) * 2.2;
    // 1) 修音前 -> 修正后 之间的半透明修正拉回色带
    g.fillStyle = cAccent;
    g.globalAlpha = 0.18;
    let runPts = [];
    const flushRibbon = () => {
      if (runPts.length > 1) {
        g.beginPath();
        runPts.forEach((p, k) => { const x = xOf(p.t), y = yOf(p.after); k ? g.lineTo(x, y) : g.moveTo(x, y); });
        for (let k = runPts.length - 1; k >= 0; k--) g.lineTo(xOf(runPts[k].t), yOf(runPts[k].before));
        g.closePath(); g.fill();
      }
      runPts = [];
    };
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i], prev = runPts[runPts.length - 1];
      const ok = p.before != null && p.after != null && Math.abs(p.before - p.after) < 4.5;
      if (ok && (!prev || (p.t - prev.t <= maxGap && Math.abs(p.after - prev.after) <= 2.5))) {
        runPts.push(p);
      } else {
        flushRibbon();
        if (ok) runPts.push(p);
      }
    }
    flushRibbon();
    g.globalAlpha = 1;

    // 通用断续曲线绘制器（跨休止符或大跳音自动抬笔）
    const traceCurve = (key, color, width, dash = [], alpha = 1) => {
      g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.globalAlpha = alpha;
      g.lineJoin = 'round'; g.lineCap = 'round';
      g.beginPath();
      let pen = false, prevT = -99, prevV = 0;
      for (let i = 0; i < pts.length; i++) {
        const v = pts[i][key], t = pts[i].t;
        if (v == null || !Number.isFinite(v)) { pen = false; continue; }
        if (!pen || (t - prevT) > maxGap || Math.abs(v - prevV) > 3.2) {
          g.moveTo(xOf(t), yOf(v)); pen = true;
        } else {
          g.lineTo(xOf(t), yOf(v));
        }
        prevT = t; prevV = v;
      }
      g.stroke();
      g.setLineDash([]); g.globalAlpha = 1;
    };

    traceCurve('ref', cText, 1.5, [5, 4], 0.58);
    traceCurve('before', cMuted, 1.8, [], 0.88);
    traceCurve('after', cAccent, 2.6, [], 1);
  }
  g.restore();

  // 底部入点节奏对齐条
  if (showTiming) {
    const tTop = pitchBot + 4, tMid = tTop + timingH / 2;
    g.fillStyle = cLine; g.fillRect(gutter + 1, tTop, plotW, 1);
    g.fillStyle = cMuted; g.font = '10.5px "Microsoft YaHei UI", sans-serif';
    g.textAlign = 'right'; g.textBaseline = 'middle';
    g.fillText('入点', gutter - 6, tMid);

    g.strokeStyle = cLine; g.globalAlpha = 0.6; g.beginPath();
    g.moveTo(gutter + 1, Math.round(tMid) + 0.5); g.lineTo(w - padR, Math.round(tMid) + 0.5); g.stroke();
    g.globalAlpha = 1;

    const pairs = shownReport.visual?.timing?.pairs || [];
    g.save();
    g.beginPath(); g.rect(gutter + 1, tTop + 1, plotW, timingH - 1); g.clip();
    for (const pair of pairs) {
      if (pair.time < viewStart - 0.4 || pair.time > viewEnd + 0.4) continue;
      const xRef = xOf(pair.time);
      const xBef = xOf(pair.time + pair.before / 1000);
      const xAft = xOf(pair.time + pair.after / 1000);
      const active = Math.abs(pair.time - pos) < 0.35;

      // 原唱基准入点竖刻度
      g.strokeStyle = cBorder; g.globalAlpha = active ? 0.95 : 0.45; g.lineWidth = 1;
      g.beginPath(); g.moveTo(xRef, tTop + 4); g.lineTo(xRef, tTop + timingH - 4); g.stroke();

      // 修音前入点 -> 修正后入点 拉回连线
      g.strokeStyle = cAccent; g.globalAlpha = active ? 1 : 0.75; g.lineWidth = active ? 2.2 : 1.6;
      g.beginPath(); g.moveTo(xBef, tMid); g.lineTo(xAft, tMid); g.stroke();
      g.globalAlpha = 1;

      g.fillStyle = cMuted;
      g.fillRect(xBef - 2.5, tMid - 2.5, 5, 5);
      g.fillStyle = cAccent;
      const sz = active ? 7 : 5.5;
      g.fillRect(xAft - sz / 2, tMid - sz / 2, sz, sz);
    }
    g.restore();
  }

  // 当前播放指针（Now Playhead）与实时曲线焦点环
  const headX = clamp(xOf(pos), gutter + 1, w - padR);
  g.strokeStyle = cAccent; g.lineWidth = 1.5; g.globalAlpha = 0.88;
  g.beginPath(); g.moveTo(headX, pitchTop); g.lineTo(headX, h - rulerH); g.stroke();
  g.globalAlpha = 1;
  g.fillStyle = cAccent;
  g.beginPath(); g.moveTo(headX - 4.5, pitchTop); g.lineTo(headX + 4.5, pitchTop); g.lineTo(headX, pitchTop + 6); g.closePath(); g.fill();

  const cur = samplePitch(pm, pos);
  if (cur.before != null && cur.before >= lo && cur.before <= hi) {
    const yb = yOf(cur.before);
    g.fillStyle = cMuted; g.fillRect(headX - 3, yb - 3, 6, 6);
  }
  if (cur.after != null && cur.after >= lo && cur.after <= hi) {
    const ya = yOf(cur.after);
    g.fillStyle = cAccent; g.fillRect(headX - 4.5, ya - 4.5, 9, 9);
    g.strokeStyle = css.getPropertyValue('--field').trim() || '#fff';
    g.lineWidth = 1.5; g.strokeRect(headX - 4.5, ya - 4.5, 9, 9);
  }

  // 悬停预览标线
  if (liveMonitor.hoverTime != null && !liveMonitor.scrubbing) {
    const hx = xOf(liveMonitor.hoverTime);
    if (hx >= gutter + 1 && hx <= w - padR) {
      g.strokeStyle = cBorder; g.lineWidth = 1; g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(hx, pitchTop); g.lineTo(hx, h - rulerH); g.stroke();
      g.setLineDash([]);
    }
  }
  return cur;
}

function updateLiveMeter(pos, cur) {
  const trackEl = $('.lv-cent-track');
  if (!shownReport) {
    $('#lv-state-tag').textContent = '等待成品';
    $('#lv-note').textContent = '—';
    $('#lv-cent-before').textContent = '—';
    $('#lv-cent-after').textContent = '—';
    const pill = $('#lv-pull-pill'); pill.textContent = '—'; pill.dataset.active = 'false';
    trackEl.dataset.live = 'false';
    $('#lv-onset-label').textContent = '入点同步';
    $('#lv-onset-val').textContent = '—';
    return;
  }

  const modeName = state.sel === 1 ? '草稿监看' : state.sel === 0 ? '原声监听' : `成品 V${shownReport.version}`;
  $('#lv-state-tag').textContent = `${modeName} · ${clock(pos, true)}`;
  $('#lv-spec-active-name').textContent = state.sel === 1 ? '草稿' : '成品';

  let sample = cur;
  const hasNow = sample && sample.after != null && (sample.ref != null || sample.before != null);
  if (hasNow) {
    liveMonitor.lastVoiced = sample;
    liveMonitor.lastVoicedAt = pos;
  } else if (liveMonitor.lastVoiced && Math.abs(pos - liveMonitor.lastVoicedAt) <= 0.35) {
    sample = liveMonitor.lastVoiced;
  } else {
    sample = null;
  }

  if (sample && sample.after != null) {
    $('#lv-note').textContent = midiToName(sample.after);
    if (sample.ref != null && sample.before != null) {
      const bCents = foldCents(sample.before - sample.ref);
      const aCents = foldCents(sample.after - sample.ref);
      const pull = Math.abs(bCents - aCents);
      const fmtC = v => `${v > 0 ? '+' : ''}${v.toFixed(0)}¢`;
      $('#lv-cent-before').textContent = fmtC(bCents);
      $('#lv-cent-after').textContent = fmtC(aCents);
      const pill = $('#lv-pull-pill');
      pill.textContent = pull >= 1.5 ? `拉回 ${pull.toFixed(0)}¢` : '原音准';
      pill.dataset.active = String(pull >= 6);

      const pB = clamp(50 + (bCents / 100) * 50, 2, 98);
      const pA = clamp(50 + (aCents / 100) * 50, 2, 98);
      trackEl.style.setProperty('--b-pos', `${pB.toFixed(1)}%`);
      trackEl.style.setProperty('--a-pos', `${pA.toFixed(1)}%`);
      trackEl.style.setProperty('--bar-left', `${Math.min(pB, pA).toFixed(1)}%`);
      trackEl.style.setProperty('--bar-width', `${Math.abs(pB - pA).toFixed(1)}%`);
      trackEl.dataset.live = 'true';
    } else if (sample.before != null) {
      const shift = (sample.after - sample.before) * 100;
      $('#lv-cent-before').textContent = midiToName(sample.before);
      $('#lv-cent-after').textContent = `${shift >= 0 ? '+' : ''}${shift.toFixed(0)}¢`;
      const pill = $('#lv-pull-pill');
      pill.textContent = Math.abs(shift) >= 2 ? `移调 ${Math.abs(shift).toFixed(0)}¢` : '保持原音';
      pill.dataset.active = String(Math.abs(shift) >= 6);
      trackEl.dataset.live = 'false';
    }
  } else {
    const p = shownReport.visual?.pitch;
    $('#lv-note').textContent = state.playing ? '伴奏' : '待发声';
    $('#lv-cent-before').textContent = p?.available ? `中位 ${p.before_median.toFixed(1)}¢` : '—';
    $('#lv-cent-after').textContent = p?.available ? `中位 ${p.after_median.toFixed(1)}¢` : '—';
    const pill = $('#lv-pull-pill');
    pill.textContent = p?.available ? '间奏 / 休止' : '无音高数据';
    pill.dataset.active = 'false';
    trackEl.dataset.live = 'false';
  }

  // 最近字头入点同步状态
  const pairs = shownReport.visual?.timing?.pairs || [];
  let nearest = null, bestDist = Infinity;
  for (const p of pairs) {
    const d = Math.abs(p.time - pos);
    if (d < bestDist) { bestDist = d; nearest = p; }
  }
  const fmtMs = v => `${v > 0 ? '+' : ''}${Math.round(v)}ms`;
  if (nearest && bestDist <= 1.5) {
    $('#lv-onset-label').textContent = `入点 ${clock(nearest.time)}`;
    $('#lv-onset-val').textContent = `${fmtMs(nearest.before)} → ${fmtMs(nearest.after)}`;
  } else if (shownReport.visual?.timing?.available) {
    const tm = shownReport.visual.timing;
    $('#lv-onset-label').textContent = '入点中位';
    $('#lv-onset-val').textContent = `${Math.round(tm.before_median_ms)} → ${Math.round(tm.after_median_ms)}ms`;
  } else {
    $('#lv-onset-label').textContent = '入点对齐';
    $('#lv-onset-val').textContent = '样本不足';
  }
}

function drawLiveSpec(css) {
  const canvas = $('#lv-spec'); if (!canvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = devicePixelRatio || 1;
  const W = Math.round(rect.width * dpr), H = Math.round(rect.height * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = rect.width, h = rect.height;
  g.clearRect(0, 0, w, h);

  const cMuted = css.getPropertyValue('--muted').trim() || '#655563';
  const cLine = css.getPropertyValue('--line').trim() || '#ecd1dc';
  const cAccent = css.getPropertyValue('--accent').trim() || '#b52f68';
  const fontMono = css.getPropertyValue('--mono').trim() || 'Consolas, monospace';

  if (!shownReport) {
    g.fillStyle = cMuted;
    g.font = '12.5px "Microsoft YaHei UI", sans-serif';
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('生成成品后显示实时前后频谱对比', w / 2, h / 2);
    return;
  }

  const padL = 32, padR = 10, padT = 8, padB = 18;
  const plotW = Math.max(20, w - padL - padR), plotH = Math.max(20, h - padT - padB);
  const useLive = liveMonitor.specLive && (liveMonitor.specBefore || liveMonitor.specAfter);
  const centers = useLive ? LIVE_SPEC_HZ : (shownReport.spectrum?.centers || LIVE_SPEC_HZ);
  const sBefore = useLive ? liveMonitor.specBefore : shownReport.spectrum?.before;
  const sAfter = useLive ? liveMonitor.specAfter : shownReport.spectrum?.output;

  const minHz = centers[0] || 40, maxHz = centers[centers.length - 1] || 16000;
  const xOfHz = hz => padL + (Math.log(Math.max(hz, minHz) / minHz) / Math.log(maxHz / minHz)) * plotW;

  const vals = [...(sBefore || []), ...(sAfter || [])].filter(v => v != null && Number.isFinite(v));
  const hiDb = vals.length ? Math.max(-12, Math.ceil(Math.max(...vals) / 10) * 10 + 4) : 0;
  const loDb = hiDb - 64;
  const yOfDb = db => padT + clamp((hiDb - db) / (hiDb - loDb), 0, 1) * plotH;

  g.font = `10px ${fontMono}`;
  g.strokeStyle = cLine; g.lineWidth = 1;
  for (let i = 0; i <= 2; i++) {
    const db = hiDb - i * 28;
    const yy = Math.round(yOfDb(db)) + 0.5;
    g.globalAlpha = 0.55;
    g.beginPath(); g.moveTo(padL, yy); g.lineTo(w - padR, yy); g.stroke();
    g.globalAlpha = 1;
    g.fillStyle = cMuted; g.textAlign = 'right'; g.textBaseline = 'middle';
    g.fillText(`${Math.round(db)}`, padL - 5, yy);
  }
  g.textAlign = 'center'; g.textBaseline = 'middle';
  for (const [hz, label] of [[100, '100Hz'], [1000, '1kHz'], [10000, '10kHz']]) {
    if (hz < minHz || hz > maxHz) continue;
    const xx = Math.round(xOfHz(hz)) + 0.5;
    g.globalAlpha = 0.45;
    g.beginPath(); g.moveTo(xx, padT); g.lineTo(xx, padT + plotH); g.stroke();
    g.globalAlpha = 1;
    g.fillStyle = cMuted;
    g.fillText(label, xx, h - padB / 2);
  }

  g.save();
  g.beginPath(); g.rect(padL, padT, plotW, plotH); g.clip();

  const drawSpecLine = (arr, color, width, fillAlpha = 0) => {
    if (!arr?.length) return;
    const pts = [];
    for (let i = 0; i < Math.min(arr.length, centers.length); i++) {
      if (arr[i] != null && Number.isFinite(arr[i])) pts.push([xOfHz(centers[i]), yOfDb(arr[i])]);
    }
    if (pts.length < 2) return;
    if (fillAlpha > 0) {
      g.fillStyle = color; g.globalAlpha = fillAlpha;
      g.beginPath();
      g.moveTo(pts[0][0], padT + plotH);
      for (const [px, py] of pts) g.lineTo(px, py);
      g.lineTo(pts[pts.length - 1][0], padT + plotH);
      g.closePath(); g.fill();
    }
    g.strokeStyle = color; g.lineWidth = width; g.globalAlpha = 1;
    g.lineJoin = 'round'; g.lineCap = 'round';
    g.beginPath();
    pts.forEach(([px, py], i) => i ? g.lineTo(px, py) : g.moveTo(px, py));
    g.stroke();
  };

  drawSpecLine(sBefore, cMuted, 1.6, 0);
  drawSpecLine(sAfter, cAccent, 2.2, 0.14);
  g.restore();
}

function drawLiveMonitor(pos = currentLivePos()) {
  const css = getComputedStyle(document.documentElement);
  const cur = drawLivePitch(pos, css);
  updateLiveMeter(pos, cur);
  drawLiveSpec(css);
  liveMonitor.framesRendered++;
}

function drawReport() {
  if (!$('#pane-report').hidden) drawLiveMonitor(currentLivePos());
}

function bindLiveMonitor() {
  $$('.lv-span').forEach(btn => {
    btn.setAttribute('aria-pressed', String(+btn.dataset.span === liveMonitor.span));
    btn.addEventListener('click', () => {
      liveMonitor.span = +btn.dataset.span;
      store.set('live_span', liveMonitor.span);
      $$('.lv-span').forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
      drawLiveMonitor(currentLivePos());
    });
  });

  const canvas = $('#lv-pitch');
  const timeFromEvent = e => {
    const r = canvas.getBoundingClientRect(), gutter = 42, padR = 10;
    const plotW = Math.max(20, r.width - gutter - padR);
    const frac = clamp((e.clientX - r.left - gutter) / plotW, 0, 1);
    const dur = state.dur || shownReport?.output?.seconds || 0;
    const { viewStart, effSpan } = pitchWindowBounds(dur, currentLivePos(), liveMonitor.span);
    return clamp(viewStart + frac * effSpan, 0, dur);
  };
  canvas.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !state.ready || !shownReport) return;
    liveMonitor.scrubbing = true;
    canvas.setPointerCapture(e.pointerId);
    const t = timeFromEvent(e);
    state.pos = t; liveMonitor.syncPos = t; liveMonitor.syncAt = performance.now();
    bridge?.seek(t); setHead(t); drawLiveMonitor(t);
    e.preventDefault();
  });
  canvas.addEventListener('pointermove', e => {
    if (!shownReport) return;
    if (liveMonitor.scrubbing) {
      const t = timeFromEvent(e);
      state.pos = t; liveMonitor.syncPos = t; liveMonitor.syncAt = performance.now();
      bridge?.seek(t); setHead(t); drawLiveMonitor(t);
    } else if (state.ready) {
      liveMonitor.hoverTime = timeFromEvent(e);
      if (!state.playing) drawLiveMonitor(currentLivePos());
    }
  });
  const endScrub = () => { liveMonitor.scrubbing = false; };
  canvas.addEventListener('pointerup', endScrub);
  canvas.addEventListener('pointercancel', endScrub);
  canvas.addEventListener('pointerleave', () => {
    liveMonitor.hoverTime = null;
    if (!state.playing && !$('#pane-report').hidden) drawLiveMonitor(currentLivePos());
  });
  canvas.addEventListener('wheel', e => {
    if (!shownReport) return;
    e.preventDefault();
    const next = clamp(Math.round(liveMonitor.span * (e.deltaY > 0 ? 1.25 : 0.8)), 4, 30);
    if (next === liveMonitor.span) return;
    liveMonitor.span = next;
    $$('.lv-span').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.span === next)));
    drawLiveMonitor(currentLivePos());
  }, { passive: false });

  $('#rp-detail-btn').addEventListener('click', () => {
    if (shownReport) openModal($('#rp-detail-modal'), $('#rp-detail-btn'));
  });
}

window.__svLiveMonitor = () => ({
  span: liveMonitor.span,
  framesRendered: liveMonitor.framesRendered,
  specLive: liveMonitor.specLive,
  hasPitch: Boolean(liveMonitor.pitchData),
  note: $('#lv-note')?.textContent,
  centBefore: $('#lv-cent-before')?.textContent,
  centAfter: $('#lv-cent-after')?.textContent,
});

function reportSeek(seconds) {
  if (!shownReport || !bridge) return;
  bridge.select(2); bridge.seek(seconds);
  state.pos = seconds; liveMonitor.syncPos = seconds; liveMonitor.syncAt = performance.now();
  if (!state.playing) bridge.toggle();
  drawLiveMonitor(seconds);
  announce('已定位报告中的对照位置');
}
async function exportReport() {
  const model = shownReport;
  if (!model || reportExporting) return;
  reportExporting = true; $('#rp-export').disabled = true;
  $('#rp-feedback').textContent = '正在生成 1080×1440 分享图…';
  try {
    const image = await ShadowReport.png(model);
    const result = JSON.parse(await call('saveReportImage', image, model.version) || '{}');
    if (result.error) throw new Error(result.error);
    $('#rp-feedback').textContent = result.saved ? `V${model.version} 分享图已保存 · 1080×1440 PNG` : '已取消保存';
    if (result.saved) announce('分享图已保存');
  } catch (error) {
    $('#rp-feedback').textContent = '分享图导出失败'; showError('无法导出分享图。', error.message);
  } finally { reportExporting = false; $('#rp-export').disabled = !shownReport; }
}

/* ═══ 视图切换：滑块 200ms；新视图淡入上移；报告页 Esc 返回 ═══ */
function switchTab(name) {
  const report = name === 'report';
  $('#tab-process').setAttribute('aria-pressed', String(!report)); $('#tab-report').setAttribute('aria-pressed', String(report));
  moveGlider($('.tabs'), report ? $('#tab-report') : $('#tab-process'), '.tab-glider');
  const show = report ? $('#pane-report') : $('#pane-process'), hide = report ? $('#pane-process') : $('#pane-report');
  if (!show.hidden) return;
  hide.hidden = true; show.hidden = false; show.classList.remove('enter'); void show.offsetWidth; show.classList.add('enter');
  $('#dock').classList.toggle('hide', report);
  syncLiveLoop();
  if (report) requestAnimationFrame(() => drawLiveMonitor(currentLivePos()));
}

/* ═══ 弹窗：打开与关闭同路径；模态时背景 inert，关闭后焦点回到触发处 ═══ */
const openModals = [];
function openModal(m, trigger) {
  m._trigger = trigger || document.activeElement; m.hidden = false; openModals.push(m);
  for (const el of [$('.topbar'), $('#content'), $('#dock'), $('#help')]) el.inert = true;
  requestAnimationFrame(() => requestAnimationFrame(() => m.classList.add('open')));
  setTimeout(() => ($('[data-initial-focus]:not(:disabled)', m) || $('input', m) ||
    $('.modal-foot .key-primary:not(:disabled)', m) || $('[data-close]:not(.modal-backdrop)', m))?.focus(), 30);
}
function closeModal(m) {
  if (m.hidden || !m.classList.contains('open') && openModals.indexOf(m) < 0) return;
  $$('[popover]:popover-open', m).forEach(p => p.hidePopover());
  m.classList.remove('open'); openModals.splice(openModals.indexOf(m), 1);
  setTimeout(() => { if (!m.classList.contains('open')) m.hidden = true; }, RM.matches ? 0 : 170);
  if (!openModals.length) for (const el of [$('.topbar'), $('#content'), $('#dock'), $('#help')]) el.inert = false;
  m._trigger?.focus?.();
}
function bindModals() {
  $$('.modal').forEach(m => {
    m.addEventListener('click', e => { if (e.target.closest('[data-close]')) closeModal(m); });
    m.addEventListener('keydown', e => {
      if (e.key !== 'Tab') return;
      const items = $$('button:not(:disabled), input:not(:disabled)', m)
        .filter(x => x.offsetParent && !x.closest('[popover]:not(:popover-open)'));
      const first = items[0], last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) { last.focus(); e.preventDefault(); }
      else if (!e.shiftKey && document.activeElement === last) { first.focus(); e.preventDefault(); }
    });
  });
  window.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    if (openModals.length) {
      const topModal = openModals[openModals.length - 1];
      const openPop = $$('[popover]', topModal).findLast(p => p.matches(':popover-open'));
      if (openPop) { openPop.hidePopover(); e.preventDefault(); return; }
      closeModal(topModal); e.preventDefault();
    }
    else if (!$('#help').hidden) closeHelp();
    else if ($('#tab-report').getAttribute('aria-pressed') === 'true') switchTab('process');
  });
  $('#err-copy').addEventListener('click', async () => {
    const btn = $('#err-copy'), gen = (btn._gen || 0) + 1; btn._gen = gen; btn.disabled = true;
    const ok = await call('copyText', btn._text || '');
    if (btn._gen !== gen) return;
    btn.disabled = false; $('use', btn).setAttribute('href', ok ? '#i-check' : '#i-copy');
    btn.setAttribute('aria-label', ok ? '已复制' : '复制失败，重试'); announce(ok ? '已复制' : '复制失败');
    setTimeout(() => { if (btn._gen === gen) { $('use', btn).setAttribute('href', '#i-copy'); btn.setAttribute('aria-label', '复制错误信息'); } }, 1600);
  });
}
function showError(message, detail) {
  const body = $('#err-body'); body.textContent = message;
  if (detail) { const pre = document.createElement('div'); pre.className = 'detail'; pre.textContent = detail; body.appendChild(pre); }
  $('#err-copy')._text = detail ? `${message}\n\n${detail}` : message;
  if ($('#err-modal').hidden) openModal($('#err-modal'));
}

/* 参数说明：非模态、可拖动；首开居中，之后保持位置；再点同一个问号关闭 */
let helpKey = null, helpPlaced = false;
function toggleHelp(btn) {
  const help = $('#help'), key = btn.dataset.help;
  if (!help.hidden && helpKey === key) { closeHelp(); return; }
  helpKey = key; help._trigger = btn;
  $('#help-title').textContent = '声音处理说明';
  $('#help-body').innerHTML = '<dl></dl><p class="note"></p>';
  for (const [k, v] of HELP) { const dt = document.createElement('dt'), dd = document.createElement('dd'); dt.textContent = k; dd.textContent = v; $('#help-body dl').append(dt, dd); }
  $('#help-body .note').textContent = AUDITION;
  if (help.hidden) {
    help.hidden = false;
    if (!helpPlaced) { help.style.left = `${(innerWidth - 300) / 2}px`; help.style.top = `${Math.max(60, (innerHeight - help.offsetHeight) / 2)}px`; helpPlaced = true; }
    requestAnimationFrame(() => requestAnimationFrame(() => help.classList.add('open')));
  }
  $('#help-close').focus({ preventScroll: true });
}
function closeHelp() {
  const help = $('#help'); help.classList.remove('open');
  setTimeout(() => { if (!help.classList.contains('open')) help.hidden = true; }, RM.matches ? 0 : 170);
  help._trigger?.focus(); helpKey = null;
}
function bindHelp() {
  $('#help-close').addEventListener('click', closeHelp);
  const help = $('#help'), head = $('#help-drag'); let drag = null;
  head.addEventListener('pointerdown', e => {
    if (e.target.closest('button')) return;
    drag = { x: e.clientX - help.offsetLeft, y: e.clientY - help.offsetTop }; head.setPointerCapture(e.pointerId);
  });
  head.addEventListener('pointermove', e => {
    if (!drag) return;
    help.style.left = `${clamp(e.clientX - drag.x, 8, innerWidth - help.offsetWidth - 8)}px`;
    help.style.top = `${clamp(e.clientY - drag.y, 8, innerHeight - 40)}px`;
  });
  head.addEventListener('pointerup', () => { drag = null; });
}

/* 设置：版本 / 分离缓存（两步确认清空）/ VST3 */
function fmtBytes(n) { return n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(2)} GiB` : `${(n / (1 << 20)).toFixed(0)} MiB`; }
async function refreshCache() {
  const info = JSON.parse(await call('cacheInfo')), btn = $('#set-cache-clear');
  $('#set-cache').textContent = fmtBytes(info.bytes); btn.disabled = info.busy || run.busy || !info.bytes;
}
const LANGUAGE_OPTIONS = [
  { value: 'auto', text: '自动识别' },
  { value: 'zh', text: '普通话' },
  { value: 'en', text: '英语' },
  { value: 'ja', text: '日语' },
  { value: 'ko', text: '韩语' },
];
let selectOwner = null;
function initSelect(btn, initial = []) {
  let list = [], current = '';
  const sync = () => {
    const hit = list.find(o => o.value === current) || list[0];
    current = hit ? hit.value : '';
    $('.set-select-text', btn).textContent = hit ? hit.text : '';
    btn.title = hit ? hit.text : '';
  };
  btn.setOptions = items => {
    list = items.map(o => ({ value: String(o.value ?? ''), text: String(o.text ?? '') }));
    sync();
  };
  Object.defineProperty(btn, 'options', { get: () => list, configurable: true });
  Object.defineProperty(btn, 'selectedOptions', {
    get: () => { const hit = list.find(o => o.value === current) || list[0]; return hit ? [hit] : []; },
    configurable: true,
  });
  Object.defineProperty(btn, 'value', {
    get: () => current,
    set: v => {
      const s = String(v ?? ''), hit = list.find(o => o.value === s);
      current = hit ? hit.value : (list[0]?.value ?? '');
      sync();
    },
    configurable: true,
  });
  btn.setOptions(initial);
  btn.addEventListener('click', () => {
    if (btn.disabled) return;
    const menu = $('#select-menu');
    if (selectOwner === btn && menu.matches(':popover-open')) { menu.hidePopover(); return; }
    openSelectMenu(btn);
  });
  btn.addEventListener('keydown', e => {
    if (btn.disabled) return;
    const menu = $('#select-menu');
    if (e.altKey && e.key === 'ArrowDown') { openSelectMenu(btn); e.preventDefault(); return; }
    if (menu.matches(':popover-open') && selectOwner === btn) return;
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    if (!list.length) return;
    const idx = Math.max(0, list.findIndex(o => o.value === current));
    const next = clamp(idx + (e.key === 'ArrowDown' ? 1 : -1), 0, list.length - 1);
    if (list[next] && list[next].value !== current) {
      btn.value = list[next].value;
      btn.dispatchEvent(new Event('change', { bubbles: true }));
    }
  });
  return btn;
}
function openSelectMenu(btn) {
  const menu = $('#select-menu');
  if (menu.matches(':popover-open')) menu.hidePopover();
  selectOwner = btn;
  menu.setAttribute('aria-label', $(`label[for="${btn.id}"]`)?.textContent || '');
  menu.textContent = '';
  for (const opt of btn.options) {
    const item = document.createElement('button');
    item.type = 'button'; item.className = 'menu-item'; item.setAttribute('role', 'option');
    item.setAttribute('aria-selected', String(opt.value === btn.value));
    item.innerHTML = '<span></span><svg class="i select-check" aria-hidden="true"><use href="#i-check"/></svg>';
    $('span', item).textContent = opt.text;
    item.title = opt.text;
    item.addEventListener('click', () => {
      const changed = btn.value !== opt.value;
      btn.value = opt.value;
      menu.hidePopover();
      btn.focus({ preventScroll: true });
      if (changed) btn.dispatchEvent(new Event('change', { bubbles: true }));
    });
    menu.appendChild(item);
  }
  const r = btn.getBoundingClientRect();
  menu.style.minWidth = `${Math.round(r.width)}px`;
  menu.style.maxWidth = `${Math.min(420, innerWidth - 24)}px`;
  btn.setAttribute('aria-expanded', 'true');
  menu.showPopover();
  const mr = menu.getBoundingClientRect();
  const top = (r.bottom + 4 + mr.height > innerHeight - 8 && r.top - 4 - mr.height >= 8)
    ? r.top - 4 - mr.height : r.bottom + 4;
  menu.style.top = `${Math.round(top)}px`;
  menu.style.left = `${Math.round(clamp(r.left, 8, Math.max(8, innerWidth - mr.width - 8)))}px`;
  ($('[aria-selected="true"]', menu) || $('.menu-item', menu))?.focus({ preventScroll: true });
}
function bindSelectMenu() {
  const menu = $('#select-menu');
  menu.addEventListener('toggle', e => {
    if (e.newState === 'open') return;
    const owner = selectOwner;
    selectOwner = null;
    if (!owner) return;
    owner.setAttribute('aria-expanded', 'false');
    if (menu.contains(document.activeElement) || document.activeElement === document.body) owner.focus({ preventScroll: true });
  });
  menu.addEventListener('keydown', e => {
    const items = $$('.menu-item', menu), i = items.indexOf(document.activeElement);
    const next = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: items.length - 1 }[e.key];
    if (next === undefined) return;
    items[clamp(next, 0, items.length - 1)]?.focus({ preventScroll: true });
    e.preventDefault();
  });
}

function rgbToHsv(hex) {
  const [r, g, b] = hex.slice(1).match(/../g).map(x => parseInt(x, 16) / 255);
  const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
  const h = d === 0 ? 0 : max === r ? 60 * (((g - b) / d + 6) % 6)
    : max === g ? 60 * ((b - r) / d + 2) : 60 * ((r - g) / d + 4);
  return { h, s: max === 0 ? 0 : d / max, v: max };
}
function hsvToHex(h, s, v) {
  h = ((h % 360) + 360) % 360;
  const f = n => { const k = (n + h / 60) % 6; return v - v * s * Math.max(0, Math.min(k, 4 - k, 1)); };
  return '#' + [f(5), f(3), f(1)].map(x => Math.round(clamp(x, 0, 1) * 255).toString(16).padStart(2, '0')).join('');
}
function bindColorPicker(picker) {
  const pop = $('#color-popover'), sv = $('#color-sv'), hue = $('#color-hue'), hexInput = $('#color-hex');
  let hsv = rgbToHsv(theme.custom), drag = false;
  const render = hex => {
    sv.style.setProperty('--h', Math.round(hsv.h));
    sv.style.setProperty('--sx', `${(hsv.s * 100).toFixed(1)}%`);
    sv.style.setProperty('--sy', `${((1 - hsv.v) * 100).toFixed(1)}%`);
    sv.setAttribute('aria-valuetext', hex.toUpperCase());
    hue.value = Math.round(hsv.h);
    if (document.activeElement !== hexInput) hexInput.value = hex.toUpperCase();
    picker.style.setProperty('--custom-swatch', hex);
  };
  const applyHsv = () => {
    const hex = hsvToHex(hsv.h, hsv.s, hsv.v);
    render(hex);
    theme.apply(theme.mode, 'custom', hex);
  };
  Object.defineProperty(picker, 'value', {
    get: () => theme.custom,
    set: c => { if (/^#[0-9a-f]{6}$/i.test(c)) { hsv = rgbToHsv(c); render(c); } },
    configurable: true,
  });
  render(theme.custom);
  picker.addEventListener('click', () => {
    if (theme.palette !== 'custom') theme.apply(theme.mode, 'custom', theme.custom);
    if (pop.matches(':popover-open')) { pop.hidePopover(); return; }
    hsv = rgbToHsv(theme.custom); render(theme.custom);
    const r = picker.getBoundingClientRect();
    picker.setAttribute('aria-expanded', 'true');
    pop.showPopover();
    const pr = pop.getBoundingClientRect();
    const top = (r.bottom + 6 + pr.height > innerHeight - 8 && r.top - 6 - pr.height >= 8)
      ? r.top - 6 - pr.height : r.bottom + 6;
    pop.style.top = `${Math.round(top)}px`;
    pop.style.left = `${Math.round(clamp(r.left, 8, Math.max(8, innerWidth - pr.width - 8)))}px`;
    sv.focus({ preventScroll: true });
  });
  pop.addEventListener('toggle', e => {
    if (e.newState === 'open') return;
    picker.setAttribute('aria-expanded', 'false');
    if (pop.contains(document.activeElement) || document.activeElement === document.body) picker.focus({ preventScroll: true });
  });
  const updateAt = e => {
    const r = sv.getBoundingClientRect();
    hsv.s = clamp((e.clientX - r.left) / r.width, 0, 1);
    hsv.v = clamp(1 - (e.clientY - r.top) / r.height, 0, 1);
    applyHsv();
  };
  sv.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    drag = true; sv.setPointerCapture(e.pointerId); sv.focus({ preventScroll: true });
    updateAt(e); e.preventDefault();
  });
  sv.addEventListener('pointermove', e => { if (drag) updateAt(e); });
  sv.addEventListener('lostpointercapture', () => { drag = false; });
  sv.addEventListener('keydown', e => {
    const d = { ArrowRight: [.03, 0], ArrowLeft: [-.03, 0], ArrowUp: [0, .03], ArrowDown: [0, -.03] }[e.key];
    if (!d) return;
    hsv.s = clamp(hsv.s + d[0], 0, 1); hsv.v = clamp(hsv.v + d[1], 0, 1);
    applyHsv(); e.preventDefault();
  });
  hue.addEventListener('input', () => { hsv.h = hue.valueAsNumber; applyHsv(); });
  hexInput.addEventListener('input', () => {
    const raw = hexInput.value.trim(), norm = raw.startsWith('#') ? raw : '#' + raw;
    if (/^#[0-9a-f]{6}$/i.test(norm)) {
      hsv = rgbToHsv(norm);
      sv.style.setProperty('--h', Math.round(hsv.h));
      sv.style.setProperty('--sx', `${(hsv.s * 100).toFixed(1)}%`);
      sv.style.setProperty('--sy', `${((1 - hsv.v) * 100).toFixed(1)}%`);
      hue.value = Math.round(hsv.h);
      theme.apply(theme.mode, 'custom', norm.toLowerCase());
    }
  });
  hexInput.addEventListener('blur', () => { hexInput.value = theme.custom.toUpperCase(); });
}

const VST_STAGE_LABELS = { declip: '削波修复', compression: '人声压缩', deess: '去齿' };
let vstBusy = false;
function syncVstBadges() {
  const activeByPath = new Map();
  $$('[data-vst-stage]').forEach(select => {
    if (select.dataset.enabled === 'true' && select.dataset.saved) {
      const key = select.dataset.saved.toLowerCase();
      if (!activeByPath.has(key)) activeByPath.set(key, []);
      activeByPath.get(key).push(VST_STAGE_LABELS[select.dataset.vstStage] || select.dataset.vstStage);
    }
  });
  $$('#vst-list li').forEach(li => {
    const wrap = $('.vst-badges', li);
    if (!wrap) return;
    wrap.textContent = '';
    const stages = activeByPath.get((li.dataset.path || '').toLowerCase()) || [];
    for (const name of stages) {
      const tag = document.createElement('em');
      tag.className = 'vst-badge';
      tag.textContent = name;
      wrap.appendChild(tag);
    }
  });
}
function syncVstRoute(select) {
  const enabled = select.dataset.enabled === 'true';
  const row = select.closest('.vst-slot');
  if (row) row.dataset.active = String(enabled && Boolean(select.dataset.saved));
  select.disabled = vstBusy || !select.options.some(option => option.value);
  $$('[data-vst-mode]', select.parentElement).forEach(button => {
    const plugin = button.dataset.vstMode === 'plugin';
    button.setAttribute('aria-pressed', String(plugin === enabled));
    button.disabled = vstBusy || (plugin ? !select.dataset.saved : !select.dataset.loaded);
  });
  syncVstBadges();
}
async function renderVst(json) {
  const plugins = JSON.parse(json), assignments = JSON.parse(await call('vstAssignments') || '{}');
  const count = $('#vst-count');
  if (count) count.textContent = plugins.length ? `已载入 ${plugins.length} 个效果器` : '支持挂载外部效果器替换内置环节';
  const routesBox = $('#vst-routes');
  if (routesBox) routesBox.hidden = !plugins.length && !Object.keys(assignments).length;
  const list = $('#vst-list'); list.textContent = '';
  plugins.forEach((p, i) => {
    const li = document.createElement('li');
    li.dataset.path = p.path;
    li.title = p.path;
    li.innerHTML = '<div class="vst-item-main"><span class="vst-item-name"></span><span class="vst-badges"></span></div>';
    $('.vst-item-name', li).textContent = p.name;
    const open = document.createElement('button');
    open.type = 'button'; open.className = 'key key-labeled vst-open';
    open.innerHTML = '<svg class="i" aria-hidden="true"><use href="#i-open"/></svg><span>界面</span>';
    open.title = '打开插件界面调整参数'; open.setAttribute('aria-label', `打开 ${p.name} 界面`);
    open.disabled = vstBusy;
    open.addEventListener('click', () => bridge.vstOpen(i));
    li.appendChild(open);
    list.appendChild(li);
  });
  $$('[data-vst-stage]').forEach(select => {
    const route = assignments[select.dataset.vstStage];
    const selected = route?.path || '';
    const opts = plugins.map(p => ({ value: p.path, text: p.name }));
    if (!selected) opts.unshift({ value: '', text: '选择插件' });
    if (selected && !plugins.some(p => p.path === selected)) opts.push({ value: selected, text: '插件不可用' });
    select.setOptions(opts);
    select.value = selected;
    select.dataset.saved = selected;
    select.dataset.enabled = String(route?.enabled === true);
    select.dataset.loaded = 'true';
    syncVstRoute(select);
  });
}
function computedBgHex() {
  const m = getComputedStyle(document.documentElement).backgroundColor.match(/\d+/g);
  return m && m.length >= 3
    ? '#' + m.slice(0, 3).map(n => (+n).toString(16).padStart(2, '0')).join('')
    : (theme.mode === 'dark' ? '#17131b' : '#fffafb');
}
function syncTheme() {
  $$('[data-scheme-choice]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.schemeChoice === theme.mode)));
  $$('[data-palette-choice]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.paletteChoice === theme.palette)));
  const customBtn = $('#theme-custom');
  if (customBtn) {
    const isCustom = theme.palette === 'custom';
    customBtn.dataset.active = String(isCustom);
    customBtn.setAttribute('aria-pressed', String(isCustom));
    customBtn.style.setProperty('--custom-swatch', theme.custom);
  }
  bridge?.setNativeTheme(theme.mode, computedBgHex());
  drawWave();
  if (!$('#pane-report').hidden) drawLiveMonitor(currentLivePos());
}

function onUpdateInfo(json) {
  const { state: result, current, latest } = JSON.parse(json);
  const messages = {
    current: '已是最新正式版 V' + current,
    ahead: '当前 V' + current + '，公开正式版 V' + latest,
    newer: '发现 V' + latest + '，当前 V' + current,
    unavailable: '目前没有可访问的正式版本',
    limited: 'GitHub 暂时限制请求，请稍后重试',
    error: '无法检查更新，请检查网络后重试',
  };
  $('#update-status').textContent = messages[result];
  $('#check-update').disabled = false;
  $('#open-update').hidden = result !== 'newer';
}

function bindSettings() {
  bindSelectMenu();
  const swatches = $('#theme-swatches'), picker = $('#theme-custom');
  for (const [id, [label, color]] of Object.entries(theme.palettes)) {
    const button = document.createElement('button');
    button.className = 'key theme-swatch'; button.type = 'button';
    button.title = label; button.setAttribute('aria-label', label);
    button.dataset.paletteChoice = id; button.style.setProperty('--swatch', color);
    button.addEventListener('click', () => theme.apply(theme.mode, id));
    swatches.insertBefore(button, picker);
  }
  bindColorPicker(picker);
  $$('[data-scheme-choice]').forEach(button => button.addEventListener('click', () => theme.apply(button.dataset.schemeChoice, theme.palette)));
  document.addEventListener('shadowvox-theme', syncTheme);
  syncTheme();
  $('#settings .modal-body').addEventListener('scroll', () => {
    $$('#settings [popover]:popover-open').forEach(p => p.hidePopover());
  }, { passive: true });
  $('#check-update').addEventListener('click', () => {
    $('#open-update').hidden = true;
    if (!bridge) { $('#update-status').textContent = '请在桌面应用中检查更新'; return; }
    $('#check-update').disabled = true; $('#update-status').textContent = '正在检查…';
    bridge.checkUpdate();
  });
  $('#open-update').addEventListener('click', () => bridge?.openUpdatePage());
  for (const btn of $$('[data-save-option]')) {
    btn.setAttribute('aria-checked', String(store.get(btn.dataset.saveOption, false) === true));
    btn.addEventListener('click', () => {
      const next = !switchOn(btn);
      btn.setAttribute('aria-checked', String(next));
      store.set(btn.dataset.saveOption, next);
    });
  }
  const language = initSelect($('#alignment-language'), LANGUAGE_OPTIONS);
  language.value = store.get('alignment_language', 'auto') || 'auto';
  language.addEventListener('change', () => store.set('alignment_language', language.value));
  $('#btn-settings').addEventListener('click', async () => {
    openModal($('#settings'), $('#btn-settings'));
    if (bridge) {
      $('#set-version').textContent = await call('appVersion');
      $('#set-author').textContent = await call('appAuthor');
      renderVst(await call('vstList')); refreshCache();
    }
  });
  const clear = $('#set-cache-clear'); let confirmTimer = 0;
  clear.addEventListener('click', async () => {
    if (!clear.classList.contains('confirm')) {
      clear.classList.add('confirm'); clear.setAttribute('aria-label', '确认清空分离缓存？再次点击确认'); clear.title = '再次点击确认清空';
      confirmTimer = setTimeout(() => { clear.classList.remove('confirm'); clear.setAttribute('aria-label', '清空分离缓存'); clear.title = '清空分离缓存'; }, 4000);
      return;
    }
    clearTimeout(confirmTimer); clear.classList.remove('confirm'); clear.setAttribute('aria-label', '清空分离缓存');
    await call('clearCache'); refreshCache(); announce('已清空分离缓存');
  });
  $('#vst-add-file').addEventListener('click', async () => renderVst(await call('vstAdd', 'file')));
  $('#vst-add-folder').addEventListener('click', async () => renderVst(await call('vstAdd', 'folder')));
  $$('[data-vst-stage]').forEach(select => {
    initSelect(select, [{ value: '', text: '选择插件' }]);
    select.addEventListener('change', async () => {
      const value = select.value;
      if (!value || select.dataset.pending) { select.value = select.dataset.saved || ''; return; }
      select.dataset.pending = 'true';
      if (await call('vstAssign', select.dataset.vstStage, value)) {
        select.dataset.saved = value;
        select.setOptions(select.options.filter(option => option.value));
      }
      delete select.dataset.pending;
      select.value = select.dataset.saved || '';
      syncVstRoute(select);
    });
    $$('[data-vst-mode]', select.parentElement).forEach(button => {
      button.addEventListener('click', async () => {
        if (button.getAttribute('aria-pressed') === 'true' || select.dataset.pending) return;
        const enabled = button.dataset.vstMode === 'plugin';
        select.dataset.pending = 'true';
        if (await call('vstToggle', select.dataset.vstStage, enabled)) select.dataset.enabled = String(enabled);
        delete select.dataset.pending;
        syncVstRoute(select);
      });
    });
  });
}
function onVstStatus(json) {
  const s = JSON.parse(json); $('#vst-status').textContent = s.text;
  vstBusy = s.busy;
  $$('#vst-list .key, #vst-add-file, #vst-add-folder').forEach(b => { b.disabled = vstBusy; });
  $$('[data-vst-stage]').forEach(syncVstRoute);
}


function onDrop(json) {
  const { paths, x, y } = JSON.parse(json), el = document.elementFromPoint(x, y);
  if (run.busy) { announce('处理中不能更换文件'); return; }
  const lyrics = paths.find(p => /\.lrc$/i.test(p));
  if (lyrics && el?.closest('.song-input')) { chooseInput('lyrics', lyrics); return; }
  const chip = el?.closest('.chip') || el?.closest('.dry-input')?.querySelector('.chip');
  const audioPaths = paths.filter(p => /\.(wav|mp3|flac|m4a|aac|ogg|aiff|wma)$/i.test(p));
  if (chip && audioPaths.length > 1) { announce('请一次拖入一个音频文件'); return; }
  const audio = audioPaths[0];
  if (chip && audio && chip.dataset.kind !== 'lyrics') { chooseInput(chip.dataset.kind, audio); return; }
  if (el?.closest('#out-card')) {
    const dir = paths.find(p => !/\.[a-z0-9]{2,4}$/i.test(p));
    if (dir) { setOutput(dir); return; }
  }
  announce('请把音频拖到原曲或干音框，把歌词拖到 LRC，把文件夹拖到输出目录');
}

/* ═══ 处理特效：粉色方形粒子缓慢上升；开始淡入，结束沿原路淡出 ═══ */
const fxState = { on: false, parts: [], raf: 0 };
function fx(on) {
  const canvas = $('#fx');
  if (on === fxState.on) return;
  fxState.on = on; canvas.classList.toggle('on', on && !RM.matches);
  if (on && !RM.matches && !fxState.raf) fxState.raf = requestAnimationFrame(fxFrame);
}
function fxFrame(now) {
  const canvas = $('#fx'), w = innerWidth, h = innerHeight, dpr = devicePixelRatio || 1;
  if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const g = canvas.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const band = g.createLinearGradient(0, h, 0, h * .6), a = .07 + .04 * Math.sin(now / 700);
  const colors = getComputedStyle(document.documentElement);
  const accent = colors.getPropertyValue('--accent'), accentHi = colors.getPropertyValue('--accent-hi');
  band.addColorStop(0, 'color-mix(in srgb,' + accent + ' ' + a * 100 + '%, transparent)');
  band.addColorStop(1, 'transparent');
  g.fillStyle = band; g.fillRect(0, h * .6, w, h * .4);
  if (fxState.on && fxState.parts.length < 36 && Math.random() < .3)
    fxState.parts.push({ x: Math.random() * w, y: h + 6, s: 2 + Math.random() * 3, v: .25 + Math.random() * .5, life: 0, max: 4 + Math.random() * 4, hue: Math.random() < .5 });
  fxState.parts = fxState.parts.filter(p => (p.life += 1 / 60) < p.max);
  for (const p of fxState.parts) {
    p.y -= p.v; const alpha = Math.sin(Math.PI * p.life / p.max) * .28;
    g.globalAlpha = alpha; g.fillStyle = p.hue ? accent : accentHi; g.fillRect(p.x, p.y, p.s, p.s);
  }
  g.globalAlpha = 1;
  // 淡出过渡结束后才停止绘制
  if (!fxState.on && (canvas._off ??= now) && now - canvas._off > 450) { fxState.raf = 0; fxState.parts = []; canvas._off = undefined; g.clearRect(0, 0, w, h); return; }
  if (fxState.on) canvas._off = undefined;
  fxState.raf = requestAnimationFrame(fxFrame);
}

/* 独立 EXE 验收读取界面状态 */
window.__svState = () => ({ correction: P.correction,
  sound_values: { ...P },
  strength: params().strength ?? Math.min(1.5*P.correction,50+.5*P.correction),
  mix_enabled: true, rhythm_enabled: params().rhythm ?? P.correction > 0,
  busy: run.busy, ready: state.ready, tab: $('#tab-report').getAttribute('aria-pressed') === 'true' ? 'report' : 'process' });

/* ═══ 人声五段 EQ：实时 biquad 频响曲线、节点拖动、预设与草稿联动 ═══ */
const EQ_MIN_HZ = 50, EQ_MAX_HZ = 16000, EQ_MAX_DB = 8, EQ_W = 520, EQ_H = 148, EQ_PAD_X = 28, EQ_PAD_Y = 14;
const eqX = hz => EQ_PAD_X + (EQ_W - 2 * EQ_PAD_X) * Math.log(hz / EQ_MIN_HZ) / Math.log(EQ_MAX_HZ / EQ_MIN_HZ);
const eqY = db => EQ_PAD_Y + (EQ_H - 2 * EQ_PAD_Y) * (EQ_MAX_DB - db) / (2 * EQ_MAX_DB);

function biquadMagDb(freq, f0, gainDb, q, kind, sr = 44100) {
  if (Math.abs(gainDb) < 0.01) return 0;
  const A = Math.pow(10, gainDb / 40);
  const w0 = 2 * Math.PI * f0 / sr, c0 = Math.cos(w0), s0 = Math.sin(w0);
  let b0, b1, b2, a0, a1, a2;
  if (kind === 'low_shelf') {
    const alpha = s0 / (2 * q), sq = 2 * Math.sqrt(A) * alpha;
    b0 = A * ((A + 1) - (A - 1) * c0 + sq);
    b1 = 2 * A * ((A - 1) - (A + 1) * c0);
    b2 = A * ((A + 1) - (A - 1) * c0 - sq);
    a0 = (A + 1) + (A - 1) * c0 + sq;
    a1 = -2 * ((A - 1) + (A + 1) * c0);
    a2 = (A + 1) + (A - 1) * c0 - sq;
  } else if (kind === 'high_shelf') {
    const alpha = s0 / (2 * q), sq = 2 * Math.sqrt(A) * alpha;
    b0 = A * ((A + 1) + (A - 1) * c0 + sq);
    b1 = -2 * A * ((A - 1) + (A + 1) * c0);
    b2 = A * ((A + 1) + (A - 1) * c0 - sq);
    a0 = (A + 1) - (A - 1) * c0 + sq;
    a1 = 2 * ((A - 1) - (A + 1) * c0);
    a2 = (A + 1) - (A - 1) * c0 - sq;
  } else {
    const alpha = s0 / (2 * q);
    b0 = 1 + alpha * A; b1 = -2 * c0; b2 = 1 - alpha * A;
    a0 = 1 + alpha / A; a1 = -2 * c0; a2 = 1 - alpha / A;
  }
  const w = 2 * Math.PI * freq / sr, cw = Math.cos(w), sw = Math.sin(w);
  const c2 = Math.cos(2 * w), s2 = Math.sin(2 * w);
  const nr = b0 + b1 * cw + b2 * c2, ni = -b1 * sw - b2 * s2;
  const dr = a0 + a1 * cw + a2 * c2, di = -a1 * sw - a2 * s2;
  const mag2 = (nr * nr + ni * ni) / Math.max(dr * dr + di * di, 1e-18);
  return 10 * Math.log10(Math.max(mag2, 1e-18));
}

function setVocalEq(patch, notify = true) {
  let dirty = false;
  for (const band of VOCAL_EQ_BANDS) {
    if (!Object.hasOwn(patch, band.key)) continue;
    const next = snapEq(patch[band.key]);
    if (next !== vocalEq[band.key]) { vocalEq[band.key] = next; dirty = true; }
  }
  if (!dirty) return;
  store.set('vocal_eq', vocalEq);
  renderVocalEq();
  syncVocalEqButton();
  if (notify) changed();
}

function renderVocalEq() {
  const bandsEl = $('#eq-bands'), svg = $('#eq-svg');
  if (!bandsEl || !svg) return;
  for (const band of VOCAL_EQ_BANDS) {
    const val = vocalEq[band.key];
    const card = $(`.eq-band[data-eq-key="${band.key}"]`, bandsEl);
    if (!card) continue;
    card.dataset.active = String(Math.abs(val) >= 0.05);
    $('.eq-band-val', card).textContent = `${val > 0 ? '+' : ''}${val.toFixed(1)} dB`;
    const slider = $('.eq-slider', card);
    if (slider) slider.value = String(val);
  }
  $$('#eq-presets .eq-preset').forEach(btn => {
    const preset = VOCAL_EQ_PRESETS[+btn.dataset.eqPreset];
    const match = preset && VOCAL_EQ_BANDS.every(b => Math.abs((preset.values[b.key] || 0) - vocalEq[b.key]) < 0.05);
    btn.setAttribute('aria-pressed', String(Boolean(match)));
  });
  const resetBtn = $('#eq-reset');
  if (resetBtn) resetBtn.disabled = !hasVocalEq();

  const pts = [];
  const samples = 120;
  for (let i = 0; i <= samples; i++) {
    const hz = EQ_MIN_HZ * Math.pow(EQ_MAX_HZ / EQ_MIN_HZ, i / samples);
    let totalDb = 0;
    for (const b of VOCAL_EQ_BANDS) totalDb += biquadMagDb(hz, b.freq, vocalEq[b.key], b.q, b.kind);
    pts.push([eqX(hz), eqY(clamp(totalDb, -EQ_MAX_DB, EQ_MAX_DB))]);
  }
  const lineD = pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`).join(' ');
  const y0 = eqY(0).toFixed(1);
  const fillD = `${lineD} L${pts[pts.length - 1][0].toFixed(1)} ${y0} L${pts[0][0].toFixed(1)} ${y0} Z`;
  const curve = $('.eq-curve', svg), fill = $('.eq-fill', svg);
  if (curve) curve.setAttribute('d', lineD);
  if (fill) fill.setAttribute('d', fillD);
  for (const b of VOCAL_EQ_BANDS) {
    const node = $(`.eq-node[data-eq-node="${b.key}"]`, svg);
    if (!node) continue;
    let atDb = 0;
    for (const other of VOCAL_EQ_BANDS) atDb += biquadMagDb(b.freq, other.freq, vocalEq[other.key], other.q, other.kind);
    node.setAttribute('cx', eqX(b.freq).toFixed(1));
    node.setAttribute('cy', eqY(clamp(atDb, -EQ_MAX_DB, EQ_MAX_DB)).toFixed(1));
  }
}

function bindVocalEq() {
  const presetsEl = $('#eq-presets'), bandsEl = $('#eq-bands'), svg = $('#eq-svg');
  if (!presetsEl || !bandsEl || !svg) return;
  presetsEl.innerHTML = VOCAL_EQ_PRESETS.map((p, i) =>
    `<button class="key key-labeled eq-preset" type="button" data-eq-preset="${i}" aria-pressed="false">${p.name}</button>`).join('');
  presetsEl.addEventListener('click', e => {
    const btn = e.target.closest('.eq-preset');
    if (!btn) return;
    const preset = VOCAL_EQ_PRESETS[+btn.dataset.eqPreset];
    if (preset) setVocalEq(preset.values);
  });

  const gridFreqs = [[100, '100'], [300, '300'], [1000, '1k'], [3000, '3k'], [8000, '8k'], [16000, '16k']];
  const gridDbs = [6, 0, -6];
  const gridSvg = [
    ...gridFreqs.map(([hz, label]) => {
      const x = eqX(hz).toFixed(1);
      return `<line class="eq-grid-line" x1="${x}" y1="${EQ_PAD_Y}" x2="${x}" y2="${EQ_H - EQ_PAD_Y}"/>`
        + `<text class="eq-grid-label" x="${x}" y="${EQ_H - 2}" text-anchor="middle">${label}</text>`;
    }),
    ...gridDbs.map(db => {
      const y = eqY(db).toFixed(1);
      return `<line class="${db === 0 ? 'eq-zero-line' : 'eq-grid-line'}" x1="${EQ_PAD_X}" y1="${y}" x2="${EQ_W - EQ_PAD_X}" y2="${y}"/>`
        + `<text class="eq-grid-label" x="${EQ_PAD_X - 4}" y="${(eqY(db) + 3).toFixed(1)}" text-anchor="end">${db > 0 ? '+' + db : db}</text>`;
    }),
    '<path class="eq-fill" d=""/>',
    '<path class="eq-curve" d=""/>',
    ...VOCAL_EQ_BANDS.map(b =>
      `<circle class="eq-node" data-eq-node="${b.key}" cx="${eqX(b.freq).toFixed(1)}" cy="${eqY(0).toFixed(1)}" r="5.5"/>`),
  ].join('');
  svg.innerHTML = gridSvg;

  let activeNode = null;
  const dragUpdate = e => {
    if (!activeNode || activeNode.id !== e.pointerId) return;
    const r = svg.getBoundingClientRect();
    const frac = clamp((e.clientY - r.top) / r.height, 0, 1);
    const viewY = frac * EQ_H;
    const db = EQ_MAX_DB - ((viewY - EQ_PAD_Y) / (EQ_H - 2 * EQ_PAD_Y)) * (2 * EQ_MAX_DB);
    setVocalEq({ [activeNode.key]: db });
  };
  svg.addEventListener('pointerdown', e => {
    const node = e.target.closest('.eq-node');
    if (!node || e.button !== 0) return;
    activeNode = { id: e.pointerId, key: node.dataset.eqNode, el: node };
    node.classList.add('is-dragging');
    svg.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  svg.addEventListener('pointermove', dragUpdate);
  svg.addEventListener('lostpointercapture', () => {
    if (activeNode) activeNode.el.classList.remove('is-dragging');
    activeNode = null;
  });
  svg.addEventListener('dblclick', e => {
    const node = e.target.closest('.eq-node');
    if (node) setVocalEq({ [node.dataset.eqNode]: 0 });
  });

  bandsEl.innerHTML = VOCAL_EQ_BANDS.map(b => `<div class="eq-band" data-eq-key="${b.key}" data-active="false">
    <span class="eq-band-val">0.0 dB</span>
    <div class="eq-fader-wrap">
      <input class="eq-slider" type="range" min="-6" max="6" step="0.5" value="0" aria-label="${b.name} ${b.freqLabel}" data-eq-input="${b.key}">
    </div>
    <span class="eq-band-name">${b.name}</span>
    <span class="eq-band-freq">${b.freqLabel}</span>
  </div>`).join('');
  bandsEl.addEventListener('input', e => {
    const input = e.target.closest('.eq-slider');
    if (input) setVocalEq({ [input.dataset.eqInput]: input.valueAsNumber });
  });
  bandsEl.addEventListener('dblclick', e => {
    const band = e.target.closest('.eq-band');
    if (band) setVocalEq({ [band.dataset.eqKey]: 0 });
  });
  $('#eq-reset')?.addEventListener('click', () => {
    setVocalEq(VOCAL_EQ_PRESETS[0].values);
    announce('已重置人声 EQ');
  });
  renderVocalEq();
  syncVocalEqButton();
}

/* ═══ 启动 ═══ */
function init() {
  buildRacks(); buildPresets(); bindGenrePresets(); bindVocalEq(); paint();
  setChip('song', ''); setChip('dry', ''); setChip('lyrics', ''); setOutput(store.get('output', ''));
  $$('.chip').forEach(chip => { chip.addEventListener('click', () => chooseInput(chip.dataset.kind)); bindMarquee(chip); });
  $('#clear-lyrics').addEventListener('click', () => chooseInput('lyrics', ''));
  $('#dry-has-backing').addEventListener('click', ({ currentTarget }) => {
    currentTarget.setAttribute('aria-checked', String(!switchOn(currentTarget)));
    bridge?.invalidate();
    resetResult();
  });
  $('#out-card').addEventListener('click', async () => { const p = await call('pickOutput', store.get('output', '')); if (p) setOutput(p); });
  $('#go').addEventListener('click', onGo);
  $('#tab-process').addEventListener('click', () => switchTab('process'));
  $('#tab-report').addEventListener('click', () => switchTab('report'));
  $('#rp-reveal').addEventListener('click', () => shownReport && bridge.openFolder(shownReport.path));
  $('#rp-export').addEventListener('click', exportReport);
  $('#rp-listen').addEventListener('click', () => reportSeek(shownReport?.visual?.pitch?.window?.start || 0));
  bindLiveMonitor();
  bindPlayer(); bindModals(); bindHelp(); bindSettings();
  renderPlayer(); renderReport(null, 'none');
  requestAnimationFrame(() => moveGlider($('.tabs'), $('#tab-process'), '.tab-glider'));
  addEventListener('resize', () => { buildRuler(); renderPlayer(); drawReport(reportView, null, 1, 1); moveGlider($('.tabs'), $('.tab[aria-pressed="true"]'), '.tab-glider'); });
}
init();
if (window.qt?.webChannelTransport) {
  new QWebChannel(window.qt.webChannelTransport, channel => {
    bridge = channel.objects.bridge;
    void syncPresetSlots('list', 0, store.get('presets', {}));
    window.addEventListener('focus', () => { void syncPresetSlots(); });
    bridge.stage.connect(onStage); bridge.finished.connect(onFinished); bridge.failed.connect(onFailed);
    bridge.playerState.connect(onPlayerState); bridge.waveform.connect(onWaveform); bridge.waveformSegment.connect(onWaveSegment);
    bridge.draftState.connect(onDraftState); bridge.versionLoaded.connect(onVersionLoaded);
    bridge.filesDropped.connect(onDrop); bridge.vstStatus.connect(onVstStatus);
    bridge.updateInfo.connect(onUpdateInfo);
    refreshSound();
    syncTheme();
    bridge.setLivePreview(switchOn($('#live-preview')));
  });
}
