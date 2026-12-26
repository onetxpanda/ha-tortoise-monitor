// Web UI for the add-on. Bundled with React by esbuild at image build time (npm run build ->
// dist/app.js) and served by app/web.py with index.html. All URLs are relative, so it works
// under ingress at any path.
import React, { useState, useEffect, useCallback, useRef, useMemo, useContext, createContext } from 'react';
import { createRoot } from 'react-dom/client';

const enc = encodeURIComponent;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// ── Page visibility ───────────────────────────────────────────────────────────
// Polling pauses while the page is hidden. On return every poll runs at once and the page is
// greyed as "last known state" until each has answered. Starts as visible whatever
// document.hidden says: the HA Companion app's WebView can report hidden at load and only
// correct it later, which would leave the page blank until tapped.
const pageVis = { hidden: false, resuming: new Set(), listeners: new Set() };
const notifyPage = () => pageVis.listeners.forEach(fn => fn());
function setPageHidden(hidden) {
  if (pageVis.hidden === hidden) return;
  pageVis.hidden = hidden;
  notifyPage();
}
document.addEventListener('visibilitychange', () => setPageHidden(document.hidden));
for (const ev of ['focus', 'pageshow', 'pointerdown', 'keydown']) window.addEventListener(ev, () => setPageHidden(false), true);

// ── Connection to the add-on ──────────────────────────────────────────────────
// Every call goes through api(), so the page knows when it has lost contact instead of showing
// its last state as if it were current.
const conn = { failures: 0, lastOkAt: Date.now(), listeners: new Set() };
function noteConn(ok) {
  if (!ok && pageVis.hidden) return;  // a hidden page's requests can be throttled: not a lost add-on
  const wasLost = conn.failures >= 2;
  if (ok) { conn.failures = 0; conn.lastOkAt = Date.now(); } else conn.failures++;
  if (wasLost !== (conn.failures >= 2)) conn.listeners.forEach(fn => fn());
}
async function api(path, body) {
  let r;
  try {
    r = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch (e) { noteConn(false); throw new Error('The add-on is not answering'); }
  noteConn(r.status !== 502 && r.status !== 504);  // 502/504 come from HA's ingress proxy when the add-on isn't answering
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function useSubscribe(set) {
  const [, rerender] = useState(0);
  useEffect(() => {
    const fn = () => rerender(n => n + 1);
    set.add(fn);
    return () => set.delete(fn);
  }, [set]);
}
function useConnectionLost() { useSubscribe(conn.listeners); return conn.failures >= 2; }
function usePageState() { useSubscribe(pageVis.listeners); return { visible: !pageVis.hidden, resuming: pageVis.resuming.size > 0 }; }

// fn returns a promise resolving to true when it got fresh data. Runs now and every ms while the page is visible.
function usePoll(name, fn, ms) {
  const { visible } = usePageState();
  const prevVis = useRef(visible);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  useEffect(() => {
    const wasHidden = !prevVis.current;
    prevVis.current = visible;
    if (!visible) return;
    if (wasHidden) { pageVis.resuming.add(name); notifyPage(); }
    let cancelled = false;
    const run = () => Promise.resolve(fnRef.current()).then(ok => {
      if (!cancelled && ok && pageVis.resuming.delete(name)) notifyPage();
    });
    run();
    const id = setInterval(run, ms);
    return () => { cancelled = true; clearInterval(id); if (pageVis.resuming.delete(name)) notifyPage(); };
  }, [name, ms, visible]);
}

// The width of an element, kept up to date. Returns [ref callback, width].
function useWidth() {
  const [el, setEl] = useState(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, w];
}

// ── Toast ─────────────────────────────────────────────────────────────────────
const toastBus = { show: null };
const toast = msg => toastBus.show && toastBus.show(msg);
function Toast() {
  const [msg, setMsg] = useState(null);
  const timer = useRef(null);
  useEffect(() => {
    toastBus.show = m => { setMsg(m); clearTimeout(timer.current); timer.current = setTimeout(() => setMsg(null), 3500); };
    return () => { toastBus.show = null; };
  }, []);
  return msg ? <div className="toast" role="status">{msg}</div> : null;
}

// ── Formatting ────────────────────────────────────────────────────────────────
function dur(s) {
  if (s == null) return '';
  s = Math.round(s);
  if (s < 60) return s + ' s';
  const m = Math.round(s / 60);
  if (m < 60) return m + ' min';
  return Math.floor(m / 60) + ' h ' + String(m % 60).padStart(2, '0') + ' min';
}
const at = ts => ts ? new Date(ts * 1000).toLocaleString([], { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : '—';
const ago = ts => ts ? dur(Date.now() / 1000 - ts) + ' ago' : '';
const fmtDay = d => new Date(d + 'T12:00').toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' });
const pct = (a, b) => b ? Math.round(100 * a / b) + '%' : '—';
const R = b => ({ x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1] });

// ── App state shared by the pages ─────────────────────────────────────────────
const Ctx = createContext(null);
const useApp = () => useContext(Ctx);
const camsOf = (ov, role) => ov ? Object.entries(ov.cams).filter(([, v]) => !role || v.role === role).map(([c]) => c) : [];
const camName = (ov, c) => (ov && ov.cams[c] && ov.cams[c].name) || c;
// Review counts: the review page's own (fresh after each answer) until the next overview arrives
const countsOf = (ov, revCounts) => revCounts || Object.fromEntries(Object.entries(ov.cams).map(([c, v]) => [c, v.counts]));

// ── Routes ────────────────────────────────────────────────────────────────────
const PAGES = { review: 'Review', dataset: 'Training set', outline: 'Pen outline', training: 'Training', results: 'Results', heatmap: 'Heatmap', live: 'Live', servers: 'Training servers', jobs: 'Background jobs', storage: 'Storage' };
const JOBS = { collect: 'Collection', label: 'First pass', pass: 'Detector pass' };
function parseHash() {
  const h = (location.hash || '#review').slice(1);
  const [path, qs] = h.split('?');
  const [page, arg] = path.split('/');
  const params = Object.fromEntries(new URLSearchParams(qs || ''));
  return PAGES[page] ? { page, arg: decodeURIComponent(arg || ''), params, hash: location.hash || '#review' } : { page: 'review', arg: '', params: {}, hash: '#review' };
}
function useRoute() {
  const [r, setR] = useState(parseHash);
  useEffect(() => {
    const f = () => setR(parseHash());
    window.addEventListener('hashchange', f);
    return () => window.removeEventListener('hashchange', f);
  }, []);
  return r;
}

// ── Small pieces ──────────────────────────────────────────────────────────────
const Badge = ({ children, cls }) => children === '' || children == null ? null : <span className={'badge ' + (cls || '')}>{children}</span>;
const Dot = ({ cls }) => <i className={'dot ' + cls} />;
const Sub = ({ children }) => <span className="sub">{children}</span>;
function Img({ src, style }) {
  const [bad, setBad] = useState(false);
  useEffect(() => setBad(false), [src]);
  return bad ? null : <img src={src} style={style} alt="" onError={() => setBad(true)} />;
}
const PLACE_SHORT = { house: 'in his house', pen: 'in the pen', outside: 'outside the walls', yard: 'in the yard' };
const PLACE = { house: 'in his house', pen: 'inside the pen walls', outside: 'outside the pen walls', yard: 'in the yard (no pen outline yet)' };

function jobState(name, s) {
  if (!s) return ['', ''];
  if (!s.on) return ['bad', 'off'];
  if (name === 'label') {
    const j = s.job;
    if (j && j.status === 'running') return ['run', 'running'];
    if (j && j.status === 'queued') return ['acc', 'waiting for a server'];
    return ['ok', 'on'];
  }
  if (s.running) return ['run', 'running'];
  if (name === 'collect' && s.paused) return ['bad', 'paused: disk full'];
  if (s.last_end && s.last_ok === false) return ['bad', 'last run failed'];
  if (s.error) return ['bad', 'error'];
  return ['ok', 'on'];
}

// ── Sidebar ───────────────────────────────────────────────────────────────────
function Nav({ route, onPick }) {
  const { ov: o, revCounts } = useApp();
  const [open, setOpen] = useState({});
  const k = countsOf(o, revCounts);
  const all = camsOf(o), tr = c => k[c] ? k[c].to_review || 0 : 0, total = all.reduce((a, c) => a + tr(c), 0);
  const items = [];
  items.push({ key: 'review', href: '#review', label: 'Review', badge: <Badge cls="acc">{total || ''}</Badge>, needs: total > 0,
    kids: [['#review', 'Both cameras', <Badge>{total || ''}</Badge>], ...all.map(c => [`#review/${c}`, camName(o, c), <Badge>{tr(c) || ''}</Badge>])] });
  const trainCount = c => {
    const kc = k[c] || {};
    return (kc.pos_you || 0) + (kc.neg_you || 0) + (kc.pos_check || 0) + (kc.neg_check || 0) + (kc.neg_event || 0);
  };
  items.push({ key: 'dataset', href: `#dataset/${all[0] || ''}`, label: 'Training set',
    kids: all.map(c => [`#dataset/${c}`, camName(o, c), <Badge>{trainCount(c) || ''}</Badge>]) });
  const yardNotDrawn = camsOf(o, 'yard').some(c => !o.cams[c].outline);
  const yardMoved = camsOf(o, 'yard').some(c => o.cams[c].alignment && o.cams[c].alignment.status === 'lost');
  items.push({ key: 'outline', href: '#outline', label: 'Pen outline',
    badge: yardNotDrawn ? <Badge cls="bad">not drawn</Badge> : yardMoved ? <Badge cls="bad">camera moved</Badge> : null,
    needs: yardNotDrawn || yardMoved, kids: [] });
  const open_ = [...o.runs.running, ...o.runs.proposed, ...o.runs.approved];
  const runLab = r => {
    if (r.status === 'proposed') return 'waiting for you';
    if (r.status === 'approved') return `queued · ${r.device === 'gpu' ? 'GPU' : 'CPU'}`;
    const p = r.progress || {}, L = p.lease;
    if (L && L.state === 'waiting') return 'waiting for GPU';
    return p.epoch ? `epoch ${p.epoch}/${p.epochs} · ${r.device === 'gpu' ? 'GPU' : 'CPU'}` : (p.phase || 'starting');
  };
  items.push({ key: 'training', href: '#training', label: 'Training',
    badge: o.runs.proposed.length ? <Badge cls="acc">{o.runs.proposed.length + ' to approve'}</Badge>
      : o.runs.running.length ? <Badge cls="acc">{o.runs.running.length > 1 ? o.runs.running.length + ' running' : 'running'}</Badge> : null,
    needs: open_.length > 0, kids: [['#training', 'All runs', null], ...open_.map(r => [`#training/${r.id}`, `${camName(o, r.camera)} run ${r.id}`, <Sub>{runLab(r)}</Sub>])] });
  const detCams = all.filter(c => o.cams[c].role !== 'pool');
  items.push({ key: 'results', href: '#results', label: 'Results', kids: detCams.map(c => [`#results/${c}`, camName(o, c), <Sub>{o.cams[c].model ? 'run ' + o.cams[c].model.run : 'no detector'}</Sub>]) });
  const yardFirst = [...camsOf(o, 'yard'), ...detCams.filter(c => !camsOf(o, 'yard').includes(c))];
  items.push({ key: 'heatmap', href: '#heatmap', label: 'Heatmap', kids: yardFirst.map(c => [`#heatmap/${c}`, camName(o, c), null]) });
  const ls = (o.detection || {}).last_seen;
  items.push({ key: 'live', href: '#live', label: 'Live', badge: ls ? <Sub>{PLACE_SHORT[ls.place] || ''}</Sub> : null, kids: [] });
  const srv = o.servers || [], up = srv.filter(s => s.online);
  items.push({ key: 'servers', href: '#servers', label: 'Training servers',
    badge: !srv.length ? <Badge cls="bad">none</Badge> : !up.length ? <Badge cls="bad">offline</Badge> : null,
    needs: srv.length > 0 && !up.length,
    kids: srv.map(s => ['#servers', s.name, <><Dot cls={s.online ? 'ok' : 'bad'} /><Sub>{s.online ? (s.detect !== 'off' ? 'detecting' : 'online') : 'offline'}</Sub></>]) });
  const bad = Object.keys(JOBS).some(n => jobState(n, o.jobs[n])[0] === 'bad');
  items.push({ key: 'jobs', href: '#jobs/collect', label: 'Background jobs', badge: bad ? <Badge cls="bad">needs attention</Badge> : null, needs: bad,
    kids: Object.entries(JOBS).map(([n, l]) => { const [c, t] = jobState(n, o.jobs[n]); return [`#jobs/${n}`, l, <><Dot cls={c} /><Sub>{t}</Sub></>]; }) });
  const stg = o.storage || {};
  items.push({ key: 'storage', href: '#storage', label: 'Storage',
    badge: stg.collection_paused ? <Badge cls="bad">full</Badge> : stg.used_percent != null ? <Sub>{stg.used_percent}%</Sub> : null, kids: [] });
  return (
    <nav onClick={e => { if (e.target.closest('a')) onPick(); }}>
      {items.map(it => {
        const active = route.page === it.key;
        const isOpen = it.kids.length > 0 && (open[it.key] ?? (active || !!it.needs));
        return (
          <div key={it.key} className={'nv' + (isOpen ? ' open' : '')}>
            <div className={'nv-i' + (active ? ' on' : '')}>
              {it.kids.length
                ? <button className="chev tg" aria-label="Show or hide" aria-expanded={isOpen} onClick={() => setOpen(s => ({ ...s, [it.key]: !isOpen }))}>▶</button>
                : <span className="chev" />}
              <a href={it.href}>{it.label}</a>{it.badge}
            </div>
            {isOpen && <div className="nv-kids">
              {it.kids.map(([h, l, bd], i) => <a key={i} className={'nv-k' + (route.hash === h ? ' on' : '')} href={h}>{l}{bd}</a>)}
            </div>}
          </div>
        );
      })}
      <p className="mut ver">Tortoise Monitor {o.version}</p>
    </nav>
  );
}

// ── Review ────────────────────────────────────────────────────────────────────
function zoomAt(size, p, L, prev) {
  const [W, H] = size;
  L = Math.round(Math.min(L || (prev ? prev.L : 480), W, H));
  return { x0: Math.round(clamp(p[0] - L / 2, 0, W - L)), y0: Math.round(clamp(p[1] - L / 2, 0, H - L)), L };
}
function zoomBox(size, b) {
  const L = Math.min(Math.max(Math.max(b[2] - b[0], b[3] - b[1]) * 3, 320), size[0], size[1]);
  return zoomAt(size, [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], L);
}
const norm = (a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])].map(Math.round);

function Marks({ it, sel, drawn, fs, poolBox, refBox }) {
  const lab = (c, i) => <text x={c[1][0]} y={c[1][1] - 4} fontSize={fs}>{`${i + 1} · ${c[0].toFixed(2)} ${c[2]}`}</text>;
  return <>
    {refBox && <rect {...R(refBox)} fill="none" stroke="#4ade80" strokeOpacity="0.45" strokeWidth="2" strokeDasharray="6 4" />}
    {poolBox && <rect {...R(poolBox)} fill="rgba(0,212,255,0.10)" stroke="#00d4ff" strokeWidth="2.5" />}
    {it.hint && !it.cands.length && <><rect className="hint" {...R(it.hint)} /><text x={it.hint[0]} y={it.hint[1] - 4} fontSize={fs}>nearby frame</text></>}
    {it.cands.map((c, i) => i === sel ? null : <g key={i}><rect className="alt" {...R(c[1])} />{lab(c, i)}</g>)}
    {sel >= 0 && it.cands[sel] && <g><rect className="sel" {...R(it.cands[sel][1])} />{lab(it.cands[sel], sel)}</g>}
    {drawn && <rect className="drawn" {...R(drawn)} />}
  </>;
}

function Review({ cam, first, cls }) {
  const { ov, revCounts, setRevCounts } = useApp();
  const [st, setSt] = useState(null);
  const [err, setErr] = useState('');
  const [sel, setSel] = useState(-1);
  const [drawn, setDrawn] = useState(null);
  const [poolBox, setPoolBox] = useState(null);
  const [poolTouched, setPoolTouched] = useState(false);
  const [drawCls, setDrawCls] = useState('tortoise');
  const [zoom, setZoom] = useState(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');
  const [frameRef, fw] = useWidth();
  const [zoomRef, zw] = useWidth();
  const imgRef = useRef(null), zimgRef = useRef(null), gest = useRef(null), busyRef = useRef(false);
  const it = st && st.item;
  const isClsOnly = !!cls;

  const show = useCallback(d => {
    setSt(d); setErr(''); setRevCounts(d.counts); setMsg('');
    const x = d.item;
    if (!x) { setZoom(null); setPoolBox(null); setPoolTouched(false); return; }
    if (cls) {
      const ex = x.annotations && x.annotations[cls] ? x.annotations[cls].box : null;
      const pred = x.extra_preds && x.extra_preds[cls] ? x.extra_preds[cls][1] : null;
      const b = ex || pred || null;
      setDrawn(b); setSel(-1); setPoolBox(null); setPoolTouched(false); setDrawCls(cls);
      setZoom(b ? zoomBox(x.size, b) : null);
    } else {
      const dr = x.review && x.review.box ? x.review.box : null;
      const s = dr ? -1 : (x.cands.length ? 0 : -1);
      setDrawn(dr); setSel(s); setDrawCls('tortoise');
      const pAnn = x.annotations && x.annotations.pool;
      const pPred = x.extra_preds && x.extra_preds.pool ? x.extra_preds.pool[1] : null;
      setPoolBox(pAnn ? pAnn.box : pPred);
      setPoolTouched(!!(pAnn || pPred));
      const target = dr || (s >= 0 ? x.cands[s][1] : null) || x.hint;
      setZoom(target ? zoomBox(x.size, target) : null);
    }
    if (d.after) (new Image()).src = `img?f=${enc(d.after)}&w=1600`;  // the next frame, so it shows at once
  }, [setRevCounts, cls]);
  useEffect(() => {
    api('api/review?cam=' + enc(cam) + (first ? '&first=' + enc(first) : '') + (cls ? '&cls=' + enc(cls) : '')).then(show).catch(e => setErr(e.message));
  }, [cam, first, cls, show]);

  const hasMultiPool = !isClsOnly && it && it.classes && it.classes.includes('pool');
  const tortBox = it ? (drawn || (sel >= 0 && it.cands[sel] ? it.cands[sel][1] : null)) : null;

  async function send(path, body) {
    if (busyRef.current) return;
    busyRef.current = true; setBusy(true);
    try { show(await api(path, body)); } catch (e) { toast(e.message); } finally { busyRef.current = false; setBusy(false); }
  }
  function saveMulti() {
    if (!it) return;
    const verdict = tortBox ? 'tortoise' : 'none';
    send('api/review', { file: it.file, verdict, box: tortBox, cam, extra: { pool: poolBox } });
  }
  function answer(verdict) {
    if (!it) return;
    if (hasMultiPool && verdict !== 'skip') { saveMulti(); return; }
    let box = null;
    if (verdict === 'tortoise') {
      box = isClsOnly ? drawn : (drawn || (sel >= 0 ? it.cands[sel][1] : null));
      if (!box) { setMsg(isClsOnly ? 'Drag a box around the pool first.' : 'Drag a box around him first.'); return; }
    }
    const payload = { file: it.file, verdict, box, cam };
    if (isClsOnly) payload.cls = cls;
    send('api/review', payload);
  }
  const undo = () => send('api/undo', isClsOnly ? { cam, cls } : { cam });
  function pick(i) {
    if (!it || !it.cands[i]) return;
    setDrawCls('tortoise'); setSel(i); setDrawn(null); setZoom(zoomBox(it.size, it.cands[i][1]));
  }
  const keys = useRef(null);
  keys.current = { answer, saveMulti, undo, pick, hasMultiPool };
  useEffect(() => {
    const h = e => {
      if (e.ctrlKey || e.metaKey || e.altKey || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
      const k = e.key.toLowerCase(), f = keys.current;
      if (f.hasMultiPool) {
        if (k === 'y') f.saveMulti(); else if (k === 's') f.answer('skip'); else if (k === 'z') f.undo();
        else if (/^[1-4]$/.test(k)) f.pick(+k - 1);
      } else {
        if (k === 'y') f.answer('tortoise'); else if (k === 'n') f.answer('none'); else if (k === 's') f.answer('skip'); else if (k === 'z') f.undo();
        else if (/^[1-4]$/.test(k)) f.pick(+k - 1);
      }
    };
    document.addEventListener('keydown', h);
    return () => document.removeEventListener('keydown', h);
  }, []);

  // Drag on either picture to draw a box; a tap picks the smallest box under it, or zooms there (main frame)
  function tapAt(p, isFrame) {
    if (hasMultiPool && drawCls === 'pool') {
      if (isFrame) setZoom(zoomAt(it.size, p, null, zoom));
      return;
    }
    let best = -1, area = Infinity;
    it.cands.forEach((c, i) => {
      const b = c[1], a = (b[2] - b[0]) * (b[3] - b[1]);
      if (p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3] && a < area) { best = i; area = a; }
    });
    if (best >= 0) { setSel(best); setDrawn(null); if (isFrame) setZoom(zoomBox(it.size, it.cands[best][1])); }
    else if (isFrame) setZoom(zoomAt(it.size, p, null, zoom));
  }
  const mapFrame = e => {
    const r = imgRef.current.getBoundingClientRect(), [W, H] = it.size;
    return [clamp((e.clientX - r.left) / r.width * W, 0, W), clamp((e.clientY - r.top) / r.height * H, 0, H)];
  };
  const mapZoom = e => {
    const r = zimgRef.current.getBoundingClientRect();
    return [zoom.x0 + clamp((e.clientX - r.left) / r.width, 0, 1) * zoom.L, zoom.y0 + clamp((e.clientY - r.top) / r.height, 0, 1) * zoom.L];
  };
  const drawing = (map, isFrame) => ({
    onPointerDown: e => {
      e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId);
      gest.current = { x: e.clientX, y: e.clientY, p: map(e), moved: false, isFrame };
    },
    onPointerMove: e => {
      const g = gest.current;
      if (!g || g.isFrame !== isFrame) return;
      if (Math.hypot(e.clientX - g.x, e.clientY - g.y) > 6) g.moved = true;
      if (g.moved) {
        const b = norm(g.p, map(e));
        if (!isClsOnly && drawCls === 'pool') { setPoolBox(b); setPoolTouched(true); }
        else { setDrawn(b); setSel(-1); }
      }
    },
    onPointerUp: e => {
      const g = gest.current;
      if (!g || g.isFrame !== isFrame) return;
      gest.current = null;
      const p = map(e);
      if (!g.moved) { tapAt(p, isFrame); return; }
      const b = norm(g.p, p), ok = b[2] - b[0] >= 4 && b[3] - b[1] >= 4;
      if (!isClsOnly && drawCls === 'pool') { setPoolBox(ok ? b : null); setPoolTouched(true); }
      else { setDrawn(ok ? b : null); }
      if (ok && isFrame) setZoom(zoomBox(it.size, b));
    },
    onPointerCancel: () => { gest.current = null; },
  });

  const k = countsOf(ov, revCounts), cams = cam ? [cam] : camsOf(ov), sum = f => cams.reduce((a, c) => a + (k[c] ? f(k[c]) : 0), 0);
  const isPoolMode = isClsOnly ? cls === 'pool' : (it && ov && ov.cams[it.cam]?.role === 'pool');
  return <>
    <h2>Review · {cam ? camName(ov, cam) : 'both cameras'}{isClsOnly ? ` · ${cls} labels` : ''}</h2>
    <p className="mut" style={{ margin: '0 0 4px' }}>
      {isClsOnly
        ? `${st ? st.remaining : '…'} frame(s) missing a ${cls} label (existing tortoise boxes are untouched)`
        : `${sum(x => x.to_review)} left · checked by you: ${sum(x => x.pos_you + x.neg_you + x.skipped)} · labelled by the safety checks: ${sum(x => x.pos_check)} with him, ${sum(x => x.neg_check)} without · from Frigate events: ${sum(x => x.neg_event || 0)} without him`}
    </p>
    <p className="mut" style={{ fontSize: 13, margin: '0 0 10px' }}>Drag on either picture to draw a box · tap a box to pick it · tap the frame to zoom there.</p>
    {err ? <div className="card"><p className="err">Couldn't load the next frame: {err}</p></div>
      : !st ? <p className="mut">Loading…</p>
      : !it ? <div className="card"><p>{isClsOnly ? `All ${cls} labels are complete!` : 'Nothing left to review here. New frames come in every hour.'}</p><div className="row"><button disabled={busy} onClick={undo}>Undo the last answer</button>{isClsOnly && <button onClick={() => { location.hash = `#dataset/${enc(cam)}`; }}>Back to Training set</button>}</div></div>
      : <div>
        <p style={{ margin: '0 0 8px' }}><b>{it.camName}</b> · {it.when} · {it.why}{!isClsOnly && it.review && <> · <span className="pill acc">your earlier answer: {it.review.verdict}</span></>}</p>
        {hasMultiPool && <div className="row" style={{ gap: 16, margin: '0 0 8px', alignItems: 'center', flexWrap: 'wrap' }}>
          <div className="row" style={{ gap: 6, alignItems: 'center' }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: '#4ade80' }}>Tortoise</span>
            <span className="seg" style={{ marginLeft: 0 }}>
              <button className={drawCls === 'tortoise' ? 'on' : ''} onClick={() => setDrawCls('tortoise')}>{tortBox ? 'Boxed ✓' : 'Draw'}</button>
              <button className={!tortBox ? 'no' : ''} onClick={() => { setDrawn(null); setSel(-1); }}>None</button>
            </span>
          </div>
          <div className="row" style={{ gap: 6, alignItems: 'center' }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: '#00d4ff' }}>Pool</span>
            <span className="seg" style={{ marginLeft: 0 }}>
              <button className={drawCls === 'pool' ? 'on' : ''} onClick={() => setDrawCls('pool')}>{poolBox ? 'Boxed ✓' : 'Draw'}</button>
              <button className={!poolBox ? 'no' : ''} onClick={() => { setPoolBox(null); setPoolTouched(true); }}>None</button>
            </span>
          </div>
        </div>}
        <div className="pics">
          <div className="pic" ref={frameRef} {...drawing(mapFrame, true)}>
            <img ref={imgRef} src={`img?f=${enc(it.file)}&w=1600`} alt="" draggable={false} />
            <svg viewBox={`0 0 ${it.size[0]} ${it.size[1]}`} preserveAspectRatio="none">
              <Marks it={isClsOnly ? { ...it, cands: [] } : it} sel={isClsOnly ? -1 : sel} drawn={drawn}
                     poolBox={isClsOnly ? null : poolBox} refBox={isClsOnly && it.review ? it.review.box : null}
                     fs={13 * it.size[0] / (fw || 800)} />
            </svg>
          </div>
          <div className="zoomwrap">
            {zoom
              ? <div className="pic" ref={zoomRef} {...drawing(mapZoom, false)}>
                <img ref={zimgRef} src={`crop?f=${enc(it.file)}&x=${zoom.x0}&y=${zoom.y0}&s=${zoom.L}&w=720`} alt="" draggable={false} />
                <svg viewBox={`${zoom.x0} ${zoom.y0} ${zoom.L} ${zoom.L}`} preserveAspectRatio="none">
                  <Marks it={isClsOnly ? { ...it, cands: [] } : it} sel={isClsOnly ? -1 : sel} drawn={drawn}
                         poolBox={isClsOnly ? null : poolBox} refBox={isClsOnly && it.review ? it.review.box : null}
                         fs={13 * zoom.L / (zw || 400)} />
                </svg>
              </div>
              : <span className="mut" style={{ padding: 20 }}>Tap the picture to zoom</span>}
          </div>
        </div>
        {hasMultiPool ? (
          <div className="actions" style={{ gridTemplateColumns: '2fr 1fr 1fr' }}>
            <button className="yes" disabled={busy} onClick={saveMulti}>Save <kbd>Y</kbd></button>
            <button disabled={busy} onClick={() => answer('skip')}>Skip <kbd>S</kbd></button>
            <button disabled={busy} onClick={undo}>Undo <kbd>Z</kbd></button>
          </div>
        ) : (
          <div className="actions">
            <button className="yes" disabled={busy || !(drawn || (!isClsOnly && sel >= 0))} onClick={() => answer('tortoise')}>{isPoolMode ? 'Pool here' : "That's him"} <kbd>Y</kbd></button>
            <button className="no" disabled={busy} onClick={() => answer('none')}>{isPoolMode ? 'No pool' : 'Not in this frame'} <kbd>N</kbd></button>
            <button disabled={busy} onClick={() => answer('skip')}>Can't tell <kbd>S</kbd></button>
            <button disabled={busy} onClick={undo}>Undo <kbd>Z</kbd></button>
          </div>
        )}
        <p className="mut" style={{ margin: 0 }}>{msg}</p>
      </div>}
  </>;
}

// ── Pen outline ───────────────────────────────────────────────────────────────
function Outline() {
  const { ov } = useApp();
  const cam = camsOf(ov, 'yard')[0];
  const [ol, setOl] = useState(null);
  const [err, setErr] = useState('');
  const [pts, setPts] = useState([]);
  const [hist, setHist] = useState([]);
  const [sel, setSel] = useState(-1);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [frame, setFrame] = useState('');
  const [picRef, pw] = useWidth();
  const imgRef = useRef(null), drag = useRef(null);

  const reset = st => { setOl(st); setPts(st.outline ? st.outline.poly.map(p => p.slice()) : []); setHist([]); setSel(-1); setDirty(false); };
  useEffect(() => {
    if (!cam) return;
    api('api/outline?cam=' + enc(cam)).then(st => {
      reset(st);
      const fr = st.frames || [];
      setFrame(st.outline && st.outline.frame && fr.some(f => f.file === st.outline.frame) ? st.outline.frame : fr[0] ? fr[0].file : '');
    }).catch(e => setErr(e.message));
  }, [cam]);

  const push = () => { setHist(h => [...h, pts.map(p => p.slice())].slice(-100)); setDirty(true); };
  const point = e => {
    const r = imgRef.current.getBoundingClientRect();
    return [clamp((e.clientX - r.left) / r.width, 0, 1), clamp((e.clientY - r.top) / r.height, 0, 1)];
  };
  function del() { if (sel < 0) return; push(); setPts(P => P.filter((_, j) => j !== sel)); setSel(-1); }
  function undo() { if (!hist.length) return; setPts(hist[hist.length - 1]); setHist(h => h.slice(0, -1)); setSel(-1); setDirty(true); }
  function clear() { if (!pts.length) return; push(); setPts([]); setSel(-1); }
  function suggest() { if (!ol.suggestion) return; push(); setPts(ol.suggestion.map(p => p.slice())); setSel(-1); }
  function revert() { setPts(ol.outline ? ol.outline.poly.map(p => p.slice()) : []); setHist([]); setSel(-1); setDirty(false); }
  async function save() {
    if (pts.length && pts.length < 3) { toast('An outline needs at least 3 points.'); return; }
    if (!pts.length && !confirm('Save with no outline (removes the saved one)?')) return;
    try { reset(await api('api/outline', { cam: ol.cam, poly: pts, frame })); toast('Outline saved'); } catch (e) { toast(e.message); }
  }
  async function checkAlign() {
    setBusy(true);
    try { reset(await api('api/outline/align', { cam: ol.cam })); toast('Alignment checked'); }
    catch (e) { toast(e.message); }
    finally { setBusy(false); }
  }
  async function reanchor() {
    setBusy(true);
    try {
      const st = await api('api/outline/reanchor', { cam: ol.cam });
      reset(st);
      if (st.outline && st.outline.frame) setFrame(st.outline.frame);
      toast('Re-anchored outline to current camera view');
    } catch (e) { toast(e.message); }
    finally { setBusy(false); }
  }
  const delKey = useRef(null);
  delKey.current = del;
  useEffect(() => {
    const h = e => {
      if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
      if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); delKey.current(); }
    };
    document.addEventListener('keydown', h);
    return () => document.removeEventListener('keydown', h);
  }, []);

  // Drag a point to move it; drag a small dot between two points to add one; tap empty ground to add one at the end
  const handlers = {
    onPointerDown: e => {
      if (!imgRef.current) return;
      e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId);
      const d = e.target.dataset || {}, x = e.clientX, y = e.clientY;
      if (d.i !== undefined) drag.current = { kind: 'v', i: +d.i, x, y, moved: false };
      else if (d.m !== undefined) {
        push();
        const i = +d.m + 1, p = point(e);
        setPts(P => { const n = P.slice(); n.splice(i, 0, p); return n; });
        setSel(i); drag.current = { kind: 'v', i, x, y, moved: true, pushed: true };
      } else drag.current = { kind: 'bg', x, y, moved: false };
    },
    onPointerMove: e => {
      const d = drag.current;
      if (!d) return;
      if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > 5) {
        if (d.kind === 'v' && !d.pushed) { push(); d.pushed = true; }
        d.moved = true;
      }
      if (d.kind === 'v' && d.moved) { const p = point(e); setPts(P => P.map((q, j) => j === d.i ? p : q)); setSel(d.i); }
    },
    onPointerUp: e => {
      const d = drag.current;
      if (!d) return;
      drag.current = null;
      if (d.kind === 'bg' && !d.moved) { push(); const p = point(e); setPts(P => [...P, p]); setSel(pts.length); }
      else if (d.kind === 'v' && !d.moved) setSel(d.i);
    },
    onPointerCancel: () => { drag.current = null; },
  };

  const [W, H] = (ol && ol.size) || [1, 1], k = W / (pw || 800);
  const feet = useMemo(() => ((ol && ol.feet_pts) || []).map((p, i) => <circle key={i} className="ft" cx={p[0] * W} cy={p[1] * H} r={2.5 * k} />), [ol, W, H, k]);
  if (!cam) return <><h2>Pen outline</h2><p className="mut">No camera has the yard role.</p></>;
  if (err) return <><h2>Pen outline</h2><div className="card"><p className="err">Couldn't load: {err}</p></div></>;
  if (!ol) return <><h2>Pen outline</h2><p className="mut">Loading…</p></>;
  const P = pts.map(p => [p[0] * W, p[1] * H]);
  const al = ol.alignment || null;
  const AP = !dirty && al && (al.status === 'aligned' || al.status === 'ok') && al.poly && al.shift_pct >= 0.4
    ? al.poly.map(p => [p[0] * W, p[1] * H]) : null;
  const idx = ol.frames.findIndex(f => f.file === frame);
  return <>
    <h2>Pen outline</h2>
    <div className="row" style={{ marginBottom: 8 }}>
      <button aria-label="Older frame" disabled={idx >= ol.frames.length - 1} onClick={() => setFrame(ol.frames[idx + 1].file)}>‹</button>
      <select value={frame} onChange={e => setFrame(e.target.value)}>{ol.frames.map(f => <option key={f.file} value={f.file}>{f.when}</option>)}</select>
      <button aria-label="Newer frame" disabled={idx <= 0} onClick={() => setFrame(ol.frames[idx - 1].file)}>›</button>
      <span className="mut">{dirty ? <span className="pill acc">Unsaved changes</span> : ol.outline ? `Saved ${at(ol.outline.saved)}` : <span className="err">No outline saved</span>}</span>
      {al && al.status === 'ok' && <span className="pill ok">Aligned ({al.inliers || 0} matches)</span>}
      {al && al.status === 'aligned' && <span className="pill acc">Auto-aligned · shifted {al.shift_pct}% ({al.inliers || 0} matches)</span>}
      {al && al.status === 'lost' && <span className="pill bad">Alignment lost: {al.reason || 'camera moved'}</span>}
      {al && al.status === 'no_ref' && <span className="pill bad">No reference frame — save outline again</span>}
    </div>
    <p className="mut" style={{ margin: '0 0 8px' }}>
      He counts as inside when the bottom-centre of his box (his feet) is inside this outline. <b>Far and side walls:</b> click along where the wall meets the ground on the inside. <b>Near wall</b> (bottom of the picture, seen from outside): click along where it meets the ground on <i>your</i> side, so the whole board is inside the outline — when he is against it the board hides his feet and his box ends on its top edge. Drag a point to move it; drag a small dot between points to add one. Yellow dots: where his feet have been seen.{AP && <> Dashed cyan: current auto-aligned outline.</>}
    </p>
    <div className="pic" ref={picRef}>
      {frame && <img ref={imgRef} src={`img?f=${enc(frame)}&w=1600`} alt="" draggable={false} />}
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" {...handlers}>
        {feet}
        {AP && AP.length >= 3 && <polygon points={AP.map(p => p.join(',')).join(' ')} fill="none" stroke="#38bdf8" strokeWidth={2.5 * k} strokeDasharray={`${8 * k} ${5 * k}`} style={{ pointerEvents: 'none' }} />}
        {P.length >= 2 && <polygon className="ol" points={P.map(p => p.join(',')).join(' ')} />}
        {P.length >= 2 && P.map((p, i) => { const q = P[(i + 1) % P.length]; return <circle key={'m' + i} className="mid" data-m={i} cx={(p[0] + q[0]) / 2} cy={(p[1] + q[1]) / 2} r={6 * k} />; })}
        {P.map((p, i) => <circle key={'v' + i} className={'vx' + (i === sel ? ' selv' : '')} data-i={i} cx={p[0]} cy={p[1]} r={9 * k} />)}
      </svg>
    </div>
    <div className="row" style={{ marginTop: 10 }}>
      <button className="pri" onClick={save}>Save outline</button>
      {ol.outline && <button disabled={busy} onClick={checkAlign}>{busy ? 'Checking…' : 'Check alignment'}</button>}
      {al && al.status === 'aligned' && <button disabled={busy} onClick={reanchor}>Re-anchor to current view</button>}
      <button disabled={!hist.length} onClick={undo}>Undo</button>
      <button disabled={sel < 0} onClick={del}>Delete point</button>
      {ol.suggestion && <button onClick={suggest}>Start from where he's been seen</button>}
      <button disabled={!pts.length} onClick={clear}>Clear</button>
      <button disabled={!dirty} onClick={revert}>Back to saved</button>
    </div>
  </>;
}

// ── Training ──────────────────────────────────────────────────────────────────
const STATUS = { proposed: ['Approval', 'acc'], approved: ['Queued', 'acc'], running: ['Training', 'acc'],
  done: ['Done', 'ok'], failed: ['Failed', 'bad'], stopped: ['Stopped', ''], declined: ['Declined', ''] };

function Delta({ val, prev, lowerBetter }) {
  if (val == null || prev == null) return null;
  const d = Math.round(val - prev);
  if (d === 0) return <span className="delta flat">same</span>;
  const good = lowerBetter ? d < 0 : d > 0;
  return <span className={'delta ' + (good ? 'good' : 'warn')}>{d > 0 ? '+' : ''}{d}%</span>;
}

function DatasetKpi({ k }) {
  const pos = k.pos || 0, neg = k.neg || 0, tot = pos + neg;
  const posPct = tot ? (100 * pos) / tot : 0;
  return <div>
    <div className="kpi-lbl"><span>Dataset</span><span className="kpi-val">{tot}</span></div>
    <div className="meter" title={`${pos} with him · ${neg} without him`}>
      <i className="ok" style={{ width: `${posPct}%` }} />
      <i className="neg" style={{ width: `${100 - posPct}%` }} />
    </div>
    <div className="kpi-sub">
      <span>{pos}+ / {neg}-</span>
      {k.train_days ? <span>· {k.train_days}d</span> : null}
      {k.new ? <span className="pill acc" style={{ fontSize: 11, padding: '0 5px' }}>+{k.new} new</span> : null}
    </div>
  </div>;
}

function RunCard({ r, st, focus, logOpen, log, act, toggleLog, busy }) {
  const [detOpen, setDetOpen] = useState(!!focus);
  const [label, cls] = STATUS[r.status] || [r.status, ''];
  const k = r.counts || {}, cfg = r.config || {}, res = r.result || {}, p = r.progress || {};
  const title = `#${r.id}`;
  const devTxt = (res.device || cfg.device) === 'gpu' ? 'GPU' : 'CPU';
  const specs = [
    cfg.imgsz ? `${cfg.imgsz}px` : null,
    res.epochs_run ? `${res.epochs_run}ep` : (cfg.epochs ? `${cfg.epochs}ep` : null),
    r.status !== 'proposed' ? devTxt : null,
    res.secs ? dur(res.secs) : null,
  ].filter(Boolean).join(' · ');
  const stamp = r.finished ? at(r.finished) : r.started ? at(r.started) : at(r.created);
  const logBtn = <button style={{ padding: '4px 9px', fontSize: 13 }} onClick={() => toggleLog(r.id)}>{logOpen ? 'Hide log' : 'Log'}</button>;
  const detBtn = <button style={{ padding: '4px 9px', fontSize: 13 }} onClick={() => setDetOpen(v => !v)}>{detOpen ? 'Details ▴' : 'Details ▾'}</button>;

  let visual = null;
  let actions = null;

  if (r.status === 'proposed') {
    const on = (st.servers || []).filter(s => s.online), gpuOn = on.filter(s => s.gpus > 0);
    const estG = r.estimate && r.estimate.gpu ? ` (~${dur(r.estimate.gpu.secs)})` : '';
    const estC = r.estimate && r.estimate.cpu ? ` (~${dur(r.estimate.cpu.secs)})` : '';
    visual = <div className="run-kpis">
      <DatasetKpi k={k} />
      <div>
        <div className="kpi-lbl"><span>Servers</span><span className="kpi-val">{on.length ? on.map(s => s.name).join(', ') : 'None'}</span></div>
        <div className="kpi-sub">{!on.length ? <span className="err">No training server online</span> : `${gpuOn.length} GPU ready`}</div>
      </div>
      <div>
        <div className="kpi-lbl"><span>Test split</span><span className="kpi-val">{k.test || 0}</span></div>
        <div className="kpi-sub">{k.test ? `${k.test_pos || 0}+ / ${(k.test || 0) - (k.test_pos || 0)}-` : 'No holdout yet'}</div>
      </div>
    </div>;
    actions = <>
      <button className="yes" disabled={!gpuOn.length || !!busy} onClick={() => act(r.id, 'approve', { device: 'gpu' })}>{busy === 'approve:gpu' ? 'Approving GPU…' : `Approve GPU${estG}`}</button>
      <button className="yes" disabled={!!busy} onClick={() => act(r.id, 'approve', { device: 'cpu' })}>{busy === 'approve:cpu' ? 'Approving CPU…' : `Approve CPU${estC}`}</button>
      <button disabled={!!busy} onClick={() => act(r.id, 'decline')}>{busy === 'decline' ? 'Declining…' : 'Decline'}</button>
    </>;
  } else if (r.status === 'approved') {
    visual = <div className="run-kpis">
      <DatasetKpi k={k} />
      <div style={{ gridColumn: 'span 2' }}>
        <div className="kpi-lbl"><span>Queued</span><span className="kpi-val">{cfg.device === 'gpu' ? 'Waiting for GPU' : 'Waiting for CPU'}</span></div>
        <div className="kpi-sub">{r.estimate && r.estimate[cfg.device || 'cpu'] ? `Est. ${dur(r.estimate[cfg.device || 'cpu'].secs)}` : 'Starts automatically when server is free'}</div>
      </div>
    </div>;
    actions = <button disabled={!!busy} onClick={() => act(r.id, 'stop')}>{busy === 'stop' ? 'Cancelling…' : 'Cancel'}</button>;
  } else if (r.status === 'running') {
    const es = p.epoch_secs || [], per = es.length ? es[es.length - 1] : null, L = p.lease;
    const epPct = p.epoch && p.epochs ? Math.round(100 * p.epoch / p.epochs) : 0;
    const eta = per && p.epoch && p.epochs ? dur(per * (p.epochs - p.epoch)) : null;
    visual = <div className="run-kpis">
      <div style={{ gridColumn: 'span 2' }}>
        <div className="kpi-lbl">
          <span>{p.epoch ? `Epoch ${p.epoch} / ${p.epochs}` : (p.phase || 'Starting')}</span>
          <span className="kpi-val">{p.epoch ? `${epPct}%` : '…'}</span>
        </div>
        <div className="meter"><i className="acc" style={{ width: `${Math.max(4, epPct)}%` }} /></div>
        <div className="kpi-sub">
          {L && L.state === 'waiting' && <span className="pill acc" style={{ fontSize: 11 }}>Waiting for {L.card} ({L.holder || 'busy'})</span>}
          {L && L.state === 'holding' && <span className="pill ok" style={{ fontSize: 11 }}>{L.card}{r.server_name ? ` · ${r.server_name}` : ''}</span>}
          {L && L.state === 'no arbiter' && <span className="pill bad" style={{ fontSize: 11 }}>{L.card} (no lease)</span>}
          {eta && <span>~{eta} left</span>}
          {per ? <span>· {dur(per)}/ep</span> : null}
        </div>
      </div>
      <DatasetKpi k={k} />
    </div>;
    actions = <button disabled={!!busy} onClick={() => act(r.id, 'stop')}>{busy === 'stop' ? 'Stopping…' : 'Stop'}</button>;
  } else if (r.status === 'done') {
    const T = res.test, t = T && T.this, u = T && T.in_use;
    const found = t ? t.found : res.found, withHim = t ? t.with_him : res.with_him;
    const fa = t ? t.false_alarms : res.false_alarms, withoutHim = t ? t.without_him : res.without_him;
    const fPct = withHim ? Math.round(100 * found / withHim) : null;
    const uFPct = u && u.with_him ? Math.round(100 * u.found / u.with_him) : null;
    const faPct = withoutHim ? Math.round(100 * fa / withoutHim) : null;
    const uFaPct = u && u.without_him ? Math.round(100 * u.false_alarms / u.without_him) : null;
    visual = <div className="run-kpis">
      <div title="Scored on held-out test frames not used in training">
        <div className="kpi-lbl"><span>Test · Found</span><span className="kpi-val">{fPct != null ? `${fPct}%` : '—'}</span></div>
        <div className="meter"><i className={fPct != null && fPct >= 80 ? 'ok' : 'acc'} style={{ width: `${fPct || 0}%` }} /></div>
        <div className="kpi-sub">
          {withHim ? <><span>{found}/{withHim}</span><Delta val={fPct} prev={uFPct} />{u ? <span>vs #{u.run}</span> : null}</> : <span>No test split</span>}
        </div>
      </div>
      <div title="False positives on held-out negative test frames">
        <div className="kpi-lbl"><span>Test · False alarms</span><span className="kpi-val">{faPct != null ? `${faPct}%` : '—'}</span></div>
        <div className="meter"><i className={fa ? 'bad' : 'ok'} style={{ width: `${faPct || 0}%` }} /></div>
        <div className="kpi-sub">
          {withoutHim ? <><span>{fa}/{withoutHim}</span><Delta val={faPct} prev={uFaPct} lowerBetter />{u ? <span>vs #{u.run}</span> : null}</> : <span>No negatives in test</span>}
        </div>
      </div>
      <DatasetKpi k={k} />
    </div>;
    actions = r.in_use
      ? <button disabled={!!busy} onClick={() => act(r.id, 'unuse')}>{busy === 'unuse' ? 'Updating…' : 'Stop using'}</button>
      : <button className="pri" disabled={!!busy} onClick={() => act(r.id, 'use')}>{busy === 'use' ? 'Applying…' : 'Use this detector'}</button>;
  } else if (r.status === 'failed') {
    visual = <p className="err" style={{ margin: '4px 0' }}>{res.error || 'Failed'}</p>;
  } else if (k.pos !== undefined) {
    visual = <div className="run-kpis"><DatasetKpi k={k} /></div>;
  }

  return (
    <div className="card run-card">
      <div className="run-hd">
        <div className="run-hd-l">
          <span className="pill">{r.camName}</span>
          {focus ? <span className="run-id">{title}</span> : <a className="run-id" href={`#training/${r.id}`}>{title}</a>}
          {r.in_use ? <span className="pill ok">In use</span> : <span className={'pill ' + cls}>{label}</span>}
        </div>
        <div className="run-hd-r">
          {specs && <span className="run-meta">{specs}</span>}
          <span className="run-meta">· {stamp}</span>
        </div>
      </div>
      {visual}
      {res.test && res.test.error && <p className="err" style={{ margin: '6px 0 0', fontSize: 13 }}>Test scoring error: {res.test.error}</p>}
      <div className="run-ft">
        <div className="row" style={{ marginTop: 0, gap: 6 }}>{actions}</div>
        <div className="row" style={{ marginTop: 0, gap: 6 }}>{detBtn}{r.status !== 'proposed' && r.status !== 'approved' && logBtn}</div>
      </div>
      {detOpen && <div className="run-det">
        <div><b>Timeline:</b> proposed {at(r.created)}{r.started ? ` · started ${at(r.started)}` : ''}{r.finished ? ` · ended ${at(r.finished)}` : ''}</div>
        <div><b>Model:</b> {(cfg.model || 'yolo11n.pt').replace(/\.pt$/i, '').replace(/^yolo/i, 'YOLO')} · {cfg.imgsz}px · {cfg.epochs}ep{cfg.classes && cfg.classes.length > 1 ? ` · ${cfg.classes.join(' + ')}` : ''}{res.conf != null ? ` · conf ${res.conf}` : ''}{r.server_name ? ` · ${r.server_name}` : ''}</div>
        {k.pos !== undefined && <div><b>Frames:</b> {k.pos} Him ({k.pos_you} human) · {k.neg} Not him ({k.neg_you} human){k.train_days ? ` · ${k.train_days} days` : ''}</div>}
        {k.extra_classes && Object.entries(k.extra_classes).map(([cn, es]) => <div key={cn}><b>{cn[0].toUpperCase() + cn.slice(1)} labels:</b> {es.pos} boxed · {es.neg} none ({es.you} human, {es.prelabel} prelabeled{es.missing ? `, ${es.missing} missing` : ''})</div>)}
        {res.test && res.test.this && res.test.this.extra && Object.entries(res.test.this.extra).map(([cn, eo]) => <div key={cn}><b>Test · {cn[0].toUpperCase() + cn.slice(1)}:</b> {eo.found}/{eo.with_obj} found · {eo.false_alarms}/{eo.without_obj} false alarms</div>)}
        {k.in_use_run != null && <div><b>Incremental vs #{k.in_use_run}:</b> kept {k.from_in_use} · +{k.new} new · {k.known} known{k.waiting ? ` · ${k.waiting} waiting` : ''}</div>}
        {k.test_days && k.test_days.length > 0 && <div><b>Test days:</b> {k.test_days.map(fmtDay).join(', ')} ({k.test} frames: {k.test_pos}+ / {(k.test || 0) - (k.test_pos || 0)}-)</div>}
        {k.capped && Object.keys(k.capped).length > 0 && <div><b>Day caps:</b> {Object.entries(k.capped).map(([d, ab]) => `${fmtDay(d)} ${ab[0]}→${ab[1]}`).join(', ')}</div>}
      </div>}
      {logOpen && <pre style={{ marginTop: 8 }}>{log || res.log || p.log || '(empty)'}</pre>}
    </div>
  );
}

function TestDays({ tests }) {
  return <div className="test-grid">
    {Object.entries(tests).map(([cam, t]) => {
      const iu = t.test_in_use;
      const fPct = iu && iu.with_him ? Math.round(100 * iu.found / iu.with_him) : null;
      const faPct = iu && iu.without_him ? Math.round(100 * iu.false_alarms / iu.without_him) : null;
      return <div key={cam} className="test-tile">
        <div className="test-tile-hd">
          <span>{t.camName}</span>
          {t.in_use_run != null ? <span className="pill ok" style={{ fontSize: 11 }}>Run #{t.in_use_run}</span> : <span className="pill" style={{ fontSize: 11 }}>No model</span>}
        </div>
        {(t.test > 0) ? <>
          <div className="kpi-lbl"><span>Test Found</span><span>{fPct != null ? `${fPct}% (${iu.found}/${iu.with_him})` : `${t.test_pos}+ / ${t.test_neg}-`}</span></div>
          {fPct != null && <div className="meter"><i className={fPct >= 80 ? 'ok' : 'acc'} style={{ width: `${fPct}%` }} /></div>}
          {faPct != null && <div className="kpi-sub"><span>False alarms: {faPct}% ({iu.false_alarms}/{iu.without_him})</span>{iu.waiting ? <span>· {iu.waiting} waiting</span> : null}</div>}
          <div className="kpi-sub">{t.split === 'stratified' ? `Stratified · ${t.test_pos}+ / ${t.test_neg}- · ${t.test_spots}/${t.spots} cells` : t.test_days.map(fmtDay).join(' · ')}</div>
        </> : <div className="kpi-sub">No test holdout yet (&lt;20 frames)</div>}
      </div>;
    })}
  </div>;
}

function Training({ focus }) {
  const { ov, loadOv, syncRuns, runsOwnedRef } = useApp();
  const [st, setSt] = useState(null);
  const [err, setErr] = useState('');
  const [camFilter, setCamFilter] = useState('all');
  const [hideOld, setHideOld] = useState(true);
  const [open, setOpen] = useState(() => new Set(focus ? [focus] : []));
  const [logs, setLogs] = useState({});
  const [busyRun, setBusyRun] = useState({});
  const [busyPropose, setBusyPropose] = useState({});
  const openRef = useRef(open);
  openRef.current = open;
  useEffect(() => {
    runsOwnedRef.current = true;
    return () => { runsOwnedRef.current = false; };
  }, [runsOwnedRef]);
  const load = useCallback(async () => {
    try {
      const d = await api('api/runs');
      setSt(d); syncRuns(d.runs); setErr('');
      const ids = [...openRef.current];
      if (ids.length) {
        const got = {};
        await Promise.all(ids.map(async id => {
          try { got[id] = (await api(`api/runs/${id}/log`)).log; } catch (e) { /* keep the last copy */ }
        }));
        setLogs(l => ({ ...l, ...got }));
      }
      return true;
    } catch (e) { setErr(e.message); return false; }
  }, [syncRuns]);
  const hasActive = st
    ? st.runs.some(r => r.status === 'approved' || r.status === 'running')
    : ((ov && ov.runs && ((ov.runs.approved || []).length + (ov.runs.running || []).length)) > 0);
  usePoll('runs', load, hasActive ? 2500 : 10000);
  async function toggleLog(id) {
    if (open.has(id)) { setOpen(s => { const n = new Set(s); n.delete(id); return n; }); return; }
    setOpen(s => new Set(s).add(id));
    try { const t = (await api(`api/runs/${id}/log`)).log; setLogs(l => ({ ...l, [id]: t })); } catch (e) { toast(e.message); }
  }
  async function act(id, action, body) {
    if (action === 'stop' && !confirm('Stop run ' + id + '? Training so far is thrown away.')) return;
    const key = action === 'approve' && body && body.device ? `approve:${body.device}` : action;
    setBusyRun(b => ({ ...b, [id]: key }));
    try {
      const d = await api(`api/runs/${id}/${action}`, body || {});
      setSt(d); syncRuns(d.runs);
      if (action === 'use' || action === 'unuse') loadOv();
    } catch (e) {
      toast(e.message);
    } finally {
      setBusyRun(b => { const n = { ...b }; delete n[id]; return n; });
    }
  }
  async function propose(cam) {
    setBusyPropose(b => ({ ...b, [cam]: true }));
    try {
      const d = await api('api/runs/propose', { cam });
      setSt(d); syncRuns(d.runs);
    } catch (e) {
      toast(e.message);
    } finally {
      setBusyPropose(b => { const n = { ...b }; delete n[cam]; return n; });
    }
  }

  const allRuns = st ? (focus ? st.runs.filter(r => r.id === focus) : st.runs) : [];
  const openCams = new Set((st ? st.runs : []).filter(r => r.status === 'proposed' || r.status === 'approved' || r.status === 'running').map(r => r.camera));
  const hiddenCount = focus ? 0 : allRuns.filter(r => (camFilter === 'all' || r.camera === camFilter) && (r.status === 'declined' || r.status === 'stopped')).length;
  const runs = focus ? allRuns : allRuns.filter(r => (camFilter === 'all' || r.camera === camFilter) && (!hideOld || (r.status !== 'declined' && r.status !== 'stopped')));
  const cams = camsOf(ov);
  return <>
    <h2>{focus ? (runs.length ? `Training · ${runs[0].camName} #${focus}` : 'Training') : 'Training · all runs'}</h2>
    {!focus && <div className="row" style={{ justifyContent: 'space-between', marginBottom: 10 }}>
      <span className="seg" style={{ marginLeft: 0 }}>
        <button className={camFilter === 'all' ? 'on' : ''} onClick={() => setCamFilter('all')}>All</button>
        {cams.map(c => <button key={c} className={camFilter === c ? 'on' : ''} onClick={() => setCamFilter(c)}>{camName(ov, c)}</button>)}
      </span>
      <div className="row" style={{ gap: 6 }}>
        {hiddenCount > 0 && <button style={{ fontSize: 13 }} onClick={() => setHideOld(v => !v)}>{hideOld ? `Show ${hiddenCount} stopped/declined` : 'Hide stopped/declined'}</button>}
        {cams.map(c => {
          const isBusy = !!busyPropose[c];
          const hasOpen = openCams.has(c);
          return <button key={c} style={{ fontSize: 13 }} disabled={isBusy || hasOpen} title={hasOpen ? 'A run for this camera is already open' : ''} onClick={() => propose(c)}>
            {isBusy ? `Proposing ${camName(ov, c)}…` : `+ ${camName(ov, c)}`}
          </button>;
        })}
      </div>
    </div>}
    {!focus && st && st.tests && <TestDays tests={st.tests} />}
    {err && !st ? <div className="card"><p className="err">Couldn't load the runs: {err}</p></div>
      : !st ? <p className="mut">Loading…</p>
      : !runs.length ? <div className="card"><p className="mut">{focus ? 'No such run.' : 'No runs match this filter.'}</p></div>
      : runs.map(r => <RunCard key={r.id} r={r} st={st} focus={focus} logOpen={open.has(r.id)} log={logs[r.id]} act={act} toggleLog={toggleLog} busy={busyRun[r.id]} />)}
  </>;
}

function CoverageMap({ cov }) {
  const [open, setOpen] = useState(true);
  if (!cov || !cov.cells) return null;
  const { cols, rows, cells, bg_frame, covered_cells, active_cells, strong_cells, neg_by_light } = cov;
  const negTxt = Object.entries(neg_by_light || {}).map(([k, v]) => `${k} ${v}`).join(' · ');
  return <div className="card" style={{ marginBottom: 12 }}>
    <div className="row" style={{ justifyContent: 'space-between', marginTop: 0 }}>
      <div className="row" style={{ marginTop: 0, gap: 8 }}>
        <h3 style={{ margin: 0 }}>Coverage grid ({cols}×{rows})</h3>
        <span className="pill ok" style={{ fontSize: 12 }}>{covered_cells}/{active_cells} cells</span>
        <span className="pill" style={{ fontSize: 12 }}>{strong_cells} strong (≥5)</span>
        {negTxt && <span className="mut" style={{ fontSize: 12 }}>Not him: {negTxt}</span>}
      </div>
      <button style={{ padding: '3px 9px', fontSize: 12 }} onClick={() => setOpen(v => !v)}>{open ? 'Hide' : 'Show'}</button>
    </div>
    {open && bg_frame && <div style={{ maxWidth: 640, marginTop: 8 }}>
      <div className="pic" style={{ borderRadius: 6, overflow: 'hidden' }}>
        <img src={`img?f=${enc(bg_frame)}&w=800`} alt="" />
        <svg viewBox={`0 0 ${cols * 100} ${rows * 100}`} preserveAspectRatio="none">
          {cells.map(cl => {
            const x = cl.gx * 100, y = cl.gy * 100;
            const fill = !cl.in_pen ? 'rgba(15,17,21,0.55)'
              : cl.count === 0 ? 'rgba(248,81,73,0.34)'
              : cl.count < 5 ? 'rgba(242,201,76,0.28)'
              : 'rgba(63,185,80,0.30)';
            const lightInfo = Object.entries(cl.by_light || {}).map(([k, v]) => `${k}:${v}`).join(' ');
            const aspInfo = Object.entries(cl.by_aspect || {}).map(([k, v]) => `${k}:${v}`).join(' ');
            const tip = !cl.in_pen ? 'Outside pen' : `${cl.count} Him${lightInfo ? ' · ' + lightInfo : ''}${aspInfo ? ' · ' + aspInfo : ''}`;
            return <g key={`${cl.gx}-${cl.gy}`}>
              <rect x={x} y={y} width={100} height={100} fill={fill} stroke="rgba(255,255,255,0.28)" strokeWidth="1.5">
                <title>{tip}</title>
              </rect>
              {cl.in_pen && <text x={x + 50} y={y + 56} textAnchor="middle" fontSize="22" fontWeight="700" style={{ pointerEvents: 'none' }}>{cl.count}</text>}
            </g>;
          })}
        </svg>
      </div>
      <div className="legend" style={{ marginTop: 6 }}>
        <span><i style={{ background: 'rgba(248,81,73,0.7)' }} />0 (blind spot)</span>
        <span><i style={{ background: 'rgba(242,201,76,0.75)' }} />1–4 (sparse)</span>
        <span><i style={{ background: 'rgba(63,185,80,0.75)' }} />5+ (covered)</span>
      </div>
    </div>}
  </div>;
}

// ── Training set browser ──────────────────────────────────────────────────────
function Dataset({ cam }) {
  const { ov, loadOv } = useApp();
  const c = cam || camsOf(ov, 'yard')[0] || camsOf(ov)[0];
  const [source, setSource] = useState('all');
  const [label, setLabel] = useState('all');
  const [poolFilter, setPoolFilter] = useState('all');
  const [sort, setSort] = useState('newest');
  const [page, setPage] = useState(1);
  const [st, setSt] = useState(null);
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState('');
  const [preBusy, setPreBusy] = useState(false);
  const load = useCallback((p = page, s = source, l = label, so = sort, pf = poolFilter) => {
    if (!c) return;
    api(`api/dataset?cam=${enc(c)}&source=${enc(s)}&label=${enc(l)}&sort=${enc(so)}&pool=${enc(pf)}&page=${p}&limit=48`)
      .then(d => { setSt(d); setErr(''); })
      .catch(e => setErr(e.message));
  }, [c, page, source, label, sort, poolFilter]);
  useEffect(() => { load(page, source, label, sort, poolFilter); }, [c, page, source, label, sort, poolFilter, load]);

  function setFilter(fn) { setPage(1); fn(); }
  async function runPrelabel() {
    if (preBusy) return;
    setPreBusy(true);
    try {
      const r = await api('api/prelabel/pool', { cam: c });
      toast(`Pool pre-label: ${r.prelabeled} auto-boxed, ${r.already_human} human (${r.migrated} migrated), ${r.needs_review} need review`);
      load(page, source, label, sort, poolFilter);
    } catch (e) {
      toast(e.message);
    } finally {
      setPreBusy(false);
    }
  }
  async function markNotHim(item) {
    if (busy) return;
    setBusy(item.file);
    try {
      await api('api/review', { file: item.file, verdict: 'none', box: null, cam: c });
      toast('Marked Not him (human reviewed)');
      loadOv();
      load(page, source, label, sort, poolFilter);
    } catch (e) {
      toast(e.message);
    } finally {
      setBusy('');
    }
  }

  if (err) return <><h2>Training set</h2><div className="card"><p className="err">Couldn't load: {err}</p></div></>;
  if (!st) return <><h2>Training set</h2><p className="mut">Loading…</p></>;
  const k = st.counts || {}, pk = st.pool_counts;
  const pager = st.pages > 1 && <div className="row" style={{ justifyContent: 'space-between', margin: '10px 0' }}>
    <span className="mut">{st.total} frame{st.total === 1 ? '' : 's'} · page {st.page} of {st.pages}</span>
    <div className="row" style={{ gap: 6 }}>
      <button disabled={st.page <= 1} onClick={() => setPage(p => Math.max(1, p - 1))}>← Prev</button>
      <button disabled={st.page >= st.pages} onClick={() => setPage(p => Math.min(st.pages, p + 1))}>Next →</button>
    </div>
  </div>;
  return <>
    <h2>Training set · {st.camName}</h2>
    {st.coverage && <CoverageMap cov={st.coverage} />}
    {pk && <div className="card" style={{ marginBottom: 10 }}>
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
        <div>
          <b>Pool labels (multi-class):</b> {pk.pos + pk.neg}/{k.training || 0} labeled
          <span className="mut"> · {pk.you} human · {pk.prelabel} prelabeled · {pk.missing} missing</span>
        </div>
        <div className="row" style={{ gap: 6 }}>
          <button disabled={preBusy} onClick={runPrelabel}>{preBusy ? 'Pre-labeling pool…' : 'Pre-label pool'}</button>
          {pk.missing > 0 && <button className="pri" onClick={() => { location.hash = `#review/${enc(c)}?cls=pool`; }}>Verify missing pools ({pk.missing})</button>}
        </div>
      </div>
      <div className="row" style={{ gap: 8, marginTop: 8 }}>
        <span className="mut" style={{ fontSize: 13 }}>Pool:</span>
        <span className="seg" style={{ marginLeft: 0 }}>
          <button className={poolFilter === 'all' ? 'on' : ''} onClick={() => setFilter(() => setPoolFilter('all'))}>All</button>
          <button className={poolFilter === 'prelabel' ? 'on' : ''} onClick={() => setFilter(() => setPoolFilter('prelabel'))}>Prelabeled ({pk.prelabel})</button>
          <button className={poolFilter === 'you' ? 'on' : ''} onClick={() => setFilter(() => setPoolFilter('you'))}>Human ({pk.you})</button>
          <button className={poolFilter === 'missing' ? 'on' : ''} onClick={() => setFilter(() => setPoolFilter('missing'))}>Missing ({pk.missing})</button>
          <button className={poolFilter === 'none' ? 'on' : ''} onClick={() => setFilter(() => setPoolFilter('none'))}>No pool ({pk.neg})</button>
        </span>
      </div>
    </div>}
    <div className="card">
      <div className="row" style={{ gap: 10, justifyContent: 'space-between' }}>
        <div className="row" style={{ gap: 8 }}>
          <span className="mut" style={{ fontSize: 13 }}>Reviewed:</span>
          <span className="seg" style={{ marginLeft: 0 }}>
            <button className={source === 'all' ? 'on' : ''} onClick={() => setFilter(() => setSource('all'))}>All</button>
            <button className={source === 'human' ? 'on' : ''} onClick={() => setFilter(() => setSource('human'))}>Human ({k.human || 0})</button>
            <button className={source === 'auto' ? 'on' : ''} onClick={() => setFilter(() => setSource('auto'))}>Auto ({k.auto || 0})</button>
          </span>
        </div>
        <div className="row" style={{ gap: 8 }}>
          <span className="mut" style={{ fontSize: 13 }}>Label:</span>
          <span className="seg" style={{ marginLeft: 0 }}>
            <button className={label === 'all' ? 'on' : ''} onClick={() => setFilter(() => setLabel('all'))}>Training ({k.training || 0})</button>
            <button className={label === 'pos' ? 'on' : ''} onClick={() => setFilter(() => setLabel('pos'))}>Him ({k.pos || 0})</button>
            <button className={label === 'neg' ? 'on' : ''} onClick={() => setFilter(() => setLabel('neg'))}>Not him ({k.neg || 0})</button>
            <button className={label === 'skip' ? 'on' : ''} onClick={() => setFilter(() => setLabel('skip'))}>Skipped ({k.skip || 0})</button>
            {k.uncertain > 0 && <button className={label === 'uncertain' ? 'on' : ''} onClick={() => setFilter(() => setLabel('uncertain'))}>To review ({k.uncertain})</button>}
          </span>
        </div>
        <select value={sort} onChange={e => setFilter(() => setSort(e.target.value))}>
          <option value="newest">Newest first</option>
          <option value="oldest">Oldest first</option>
        </select>
      </div>
    </div>
    {pager}
    {st.items.length ? <div className="figs" style={{ marginTop: 10 }}>{st.items.map(it => {
      const [W, H] = it.size || [16, 9];
      const labTxt = it.label === 'pos' ? 'Him' : it.label === 'neg' ? 'Not him' : it.label === 'skip' ? 'Skipped' : 'To review';
      const labCls = it.label === 'pos' ? 'ok' : it.label === 'neg' ? 'bad' : 'acc';
      const pa = it.annotations && it.annotations.pool;
      return <figure key={it.file} className="card" style={{ padding: 8, margin: 0 }}>
        <div className="pic" style={{ borderRadius: 6, overflow: 'hidden', cursor: 'pointer' }}
             onClick={() => { location.hash = `#review/${enc(c)}?first=${enc(it.file)}`; }}>
          <img loading="lazy" src={`img?f=${enc(it.file)}&w=480`} alt="" />
          {(it.box || (pa && pa.box)) && <svg viewBox={`0 0 ${W} ${H}`}>
            {pa && pa.box && <rect {...R(pa.box)} fill="rgba(0,212,255,0.08)" stroke="#00d4ff" strokeWidth="6" strokeDasharray={pa.source === 'prelabel' ? '14 8' : undefined} />}
            {it.box && <rect className="sel" {...R(it.box)} />}
          </svg>}
        </div>
        <figcaption style={{ display: 'flex', flexDirection: 'column', gap: 5, padding: '6px 2px 2px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 4, flexWrap: 'wrap' }}>
            <span>{it.when}</span>
            <span style={{ display: 'flex', gap: 4 }}>
              <span className={'pill ' + labCls} style={{ fontSize: 11, padding: '0 6px' }}>{labTxt}</span>
              {pk && (pa
                ? <span className="pill" style={{ fontSize: 11, padding: '0 6px', borderColor: '#00d4ff', color: '#00d4ff' }}>{pa.box ? (pa.source === 'prelabel' ? 'Pool (pre)' : 'Pool') : 'No pool'}</span>
                : <span className="pill bad" style={{ fontSize: 11, padding: '0 6px' }}>Pool ?</span>)}
            </span>
          </div>
          <div style={{ display: 'flex', gap: 4, justifyContent: 'flex-end' }}>
            {pk && <button style={{ padding: '2px 7px', fontSize: 12 }} onClick={() => { location.hash = `#review/${enc(c)}?cls=pool&first=${enc(it.file)}`; }}>Fix pool</button>}
            {it.label !== 'neg' && <button className="no" style={{ padding: '2px 7px', fontSize: 12 }} disabled={!!busy} onClick={() => markNotHim(it)}>Not him</button>}
            <button style={{ padding: '2px 7px', fontSize: 12 }} onClick={() => { location.hash = `#review/${enc(c)}?first=${enc(it.file)}`; }}>Edit</button>
          </div>
        </figcaption>
      </figure>;
    })}</div> : <div className="card" style={{ marginTop: 10 }}><p className="mut">No frames match these filters.</p></div>}
    {pager}
  </>;
}

// ── Results ───────────────────────────────────────────────────────────────────
function Results({ cam }) {
  const { ov, loadOv } = useApp();
  const c = cam || camsOf(ov, 'yard')[0] || camsOf(ov)[0];
  const [st, setSt] = useState(null);
  const [err, setErr] = useState('');
  const [t, setT] = useState(0);
  const [busy, setBusy] = useState('');
  useEffect(() => {
    api('api/results?cam=' + enc(c || '')).then(d => { setSt(d); setT(Date.now()); }).catch(e => setErr(e.message));
  }, [c]);
  async function feedback(kind, action, name) {
    const key = `${kind}:${name || ''}:${action}`;
    if (busy) return;
    setBusy(key);
    try {
      const res = await api('api/results/feedback', { cam: c, kind, action, name });
      if (action === 'review' && res.file) {
        location.hash = `#review/${enc(c)}?first=${enc(res.file)}`;
        return;
      }
      if (res.results) { setSt(res.results); setT(Date.now()); }
      if (action === 'not_him') { toast('Marked Not him — added to training set'); loadOv(); }
      else if (action === 'dismiss_stale') toast(`Dismissed ${res.removed || 0} old snapshot${res.removed === 1 ? '' : 's'}`);
      else toast('Removed');
    } catch (e) {
      toast(e.message);
    } finally {
      setBusy('');
    }
  }
  if (err) return <><h2>Results</h2><div className="card"><p className="err">Couldn't load: {err}</p></div></>;
  if (!st) return <><h2>Results</h2><p className="mut">Loading…</p></>;
  if (!st.model) return <><h2>Results · {st.camName}</h2>
    <div className="card"><p>No detector in use for the {st.camName.toLowerCase()} camera yet. Approve a training run; when it finishes, press “Use this detector”.</p></div></>;
  const yard = st.role === 'yard';
  const staleCount = st.outside.filter(f => !f.can_train).length;
  return <>
    <h2>Results · {st.camName}</h2>
    <p className="mut" style={{ margin: '0 0 10px' }}>Detector: run {st.model.run}, in use since {at(st.model.since)}{yard && <> · pen outline {st.outline ? 'drawn' : <span className="err">not drawn — <a href="#outline">draw it</a></span>}</>}</p>
    <div className="card"><h3>Last 24 hours</h3>
      <div className="legend">
        <span><i style={{ background: 'var(--ok)' }} />seen {yard ? 'inside the pen walls' : 'in his house'}</span>
        {yard && <span><i style={{ background: 'var(--bad)' }} />seen outside them</span>}
        <span><i style={{ background: '#5b6270' }} />not seen</span><span><i style={{ background: 'var(--btn)' }} />not running</span>
      </div>
      <div className="strip">{st.hours.map((h, i) => {
        const inside = h.seen - h.outside, cls = h.outside ? 'out' : inside ? 'in' : h.n ? 'none' : '';
        return <div key={i} className={cls} title={`${h.label}:00 · ${h.n} checks · seen in ${inside}${yard ? ` · outside the walls in ${h.outside}` : ''}${h.bad ? ` · ${h.bad} frames not used` : ''}`} />;
      })}</div>
      <div className="striplab">{st.hours.map((h, i) => <span key={i}>{i % 3 === 0 ? h.label : ''}</span>)}</div>
      {(() => {
        const bad = st.hours.reduce((a, h) => a + (h.bad || 0), 0);
        return bad > 0 && <p className="mut">Frames not used: {bad}{st.unusable && <> · last {at(st.unusable.ts)}, {st.unusable.reason}</>}</p>;
      })()}
    </div>
    {st.has_snapshot && <div className="card">
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>Last seen on this camera</h3>
        <div className="row" style={{ gap: 6 }}>
          {st.snapshot_can_train ? <>
            <button className="no" disabled={!!busy} onClick={() => feedback('last', 'not_him')}>Not him · add to training</button>
            <button disabled={!!busy} onClick={() => feedback('last', 'review')}>Fix box in Review</button>
          </> : <>
            <span className="mut" style={{ fontSize: 12 }}>No clean raw frame saved</span>
            <button disabled={!!busy} onClick={() => feedback('last', 'dismiss')}>Dismiss</button>
          </>}
        </div>
      </div>
      <div style={{ maxWidth: 800 }}><Img src={`live?name=${enc(st.cam)}.jpg&t=${t}`} style={{ width: '100%', borderRadius: 6 }} /></div>
    </div>}
    {yard && <div className="card">
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>Seen outside the pen walls ({st.outside.length})</h3>
        {staleCount > 0 && <button disabled={!!busy} onClick={() => feedback('outside', 'dismiss_stale')}>Dismiss {staleCount} without raw frame</button>}
      </div>
      {st.outside.length
        ? <div className="figs">{st.outside.map(f => <figure key={f.name}>
            <img loading="lazy" src={`live?name=outside/${enc(f.name)}`} style={{ width: '100%' }} alt="" />
            <figcaption style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <span>{f.when}</span>
              <span style={{ display: 'flex', gap: 4 }}>
                {f.can_train ? <>
                  <button className="no" style={{ padding: '2px 7px', fontSize: 12 }} disabled={!!busy} onClick={() => feedback('outside', 'not_him', f.name)}>Not him</button>
                  <button style={{ padding: '2px 7px', fontSize: 12 }} disabled={!!busy} onClick={() => feedback('outside', 'review', f.name)}>Fix box</button>
                </> : <button style={{ padding: '2px 7px', fontSize: 12 }} disabled={!!busy} title="Saved before raw frames were kept — dismiss only" onClick={() => feedback('outside', 'dismiss', f.name)}>Dismiss</button>}
              </span>
            </figcaption>
          </figure>)}</div>
        : <p className="mut">{st.outline ? 'None kept.' : 'Draw the pen outline first.'}</p>}
    </div>}
  </>;
}

// ── Heatmap ───────────────────────────────────────────────────────────────────
// Where he was on one day: his points (yard: feet; house: centre of his box) as
// heat (time spent) or as dots coloured by time of day, over a frame of that day.
const HEAT_STOPS = [[0, [40, 60, 255]], [0.35, [0, 220, 255]], [0.6, [70, 255, 60]], [0.8, [255, 225, 0]], [1, [255, 40, 0]]];
function heatColor(v) {
  for (let i = 1; i < HEAT_STOPS.length; i++) {
    if (v <= HEAT_STOPS[i][0]) {
      const [a, ca] = HEAT_STOPS[i - 1], [b, cb] = HEAT_STOPS[i], t = (v - a) / (b - a);
      return ca.map((x, j) => Math.round(x + (cb[j] - x) * t));
    }
  }
  return HEAT_STOPS[HEAT_STOPS.length - 1][1];
}
const HEAT_CSS = 'linear-gradient(90deg,' + HEAT_STOPS.map(([v, c]) => `rgb(${c.join(',')}) ${v * 100}%`).join(',') + ')';
// Each sighting adds a soft spot where he was; sightings come at a steady
// pace while he's in view, so the heat is time spent. Scaled to the busiest
// spots (99th percentile), so one long stay doesn't wash out the rest.
function drawHeat(cv, pts, size) {
  if (!cv || !size) return;
  const GW = 320, GH = Math.max(1, Math.round(GW * size[1] / size[0]));
  cv.width = GW; cv.height = GH;
  const ctx = cv.getContext && cv.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, GW, GH);
  if (!pts.length) return;
  const g = new Float32Array(GW * GH), s = GW * 0.012, R = Math.ceil(3 * s), ker = [];
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) ker.push([dx, dy, Math.exp(-(dx * dx + dy * dy) / (2 * s * s))]);
  for (const p of pts) {
    const cx = Math.round(p[0] * (GW - 1)), cy = Math.round(p[1] * (GH - 1));
    for (const [dx, dy, w] of ker) {
      const x = cx + dx, y = cy + dy;
      if (x >= 0 && y >= 0 && x < GW && y < GH) g[y * GW + x] += w;
    }
  }
  const nz = Array.from(g).filter(v => v > 0.05).sort((a, b) => a - b);
  const top = nz.length ? nz[Math.min(nz.length - 1, Math.floor(nz.length * 0.99))] : 1;
  const img = ctx.createImageData(GW, GH);
  for (let i = 0; i < g.length; i++) {
    const v = Math.min(1, g[i] / top);
    if (v < 0.03) continue;
    const [r, gg, b] = heatColor(v);
    img.data[i * 4] = r; img.data[i * 4 + 1] = gg; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = Math.round(255 * (0.25 + 0.55 * Math.sqrt(v)));
  }
  ctx.putImageData(img, 0, 0);
}
const DOT_FROM_H = 6, DOT_TO_H = 20;     // dot colours: blue in the morning to red in the evening
const dotHue = sec => 240 * (1 - clamp((sec / 3600 - DOT_FROM_H) / (DOT_TO_H - DOT_FROM_H), 0, 1));
const hhmm = ts => new Date(ts * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

function Heatmap({ cam }) {
  const { ov } = useApp();
  const c = cam || camsOf(ov, 'yard')[0] || camsOf(ov)[0];
  const [day, setDay] = useState('');
  const [st, setSt] = useState(null);
  const [err, setErr] = useState('');
  const [mode, setMode] = useState('heat');
  const [noPic, setNoPic] = useState('');
  const last = useRef('');
  const cvRef = useRef(null);
  const load = useCallback(() => api('api/heatmap?cam=' + enc(c || '') + (day ? '&day=' + day : '')).then(d => {
    const s = JSON.stringify(d);
    if (s !== last.current) { last.current = s; setSt(d); }    // unchanged data: nothing redrawn
    setErr('');
    return true;
  }).catch(e => { setErr(e.message); return false; }), [c, day]);
  usePoll('heatmap:' + c + ':' + day, load, 60000);
  useEffect(() => { if (mode === 'heat' && st) drawHeat(cvRef.current, st.points, st.size); }, [st, mode]);
  const [W, H] = (st && st.size) || [16, 9];
  const dots = useMemo(() => {
    if (!st || mode !== 'dots') return null;
    const step = Math.max(1, Math.ceil(st.points.length / 3000)), r = W / 220;
    return st.points.filter((_, i) => i % step === 0).map((p, i) =>
      <circle key={i} cx={p[0] * W} cy={p[1] * H} r={r} style={{ fill: `hsla(${dotHue(p[2])},95%,55%,.75)` }} />);
  }, [st, mode, W, H]);

  if (!c) return <><h2>Heatmap</h2><p className="mut">No cameras.</p></>;
  if (err && !st) return <><h2>Heatmap</h2><div className="card"><p className="err">Couldn't load: {err}</p></div></>;
  if (!st) return <><h2>Heatmap</h2><p className="mut">Loading…</p></>;
  const days = st.days.some(d => d.day === st.day) ? st.days : [{ day: st.day, n: 0 }, ...st.days];
  const idx = days.findIndex(d => d.day === st.day);
  const n = st.points.length;
  const yard = st.role === 'yard', O = st.outline;
  return <>
    <h2>Heatmap · {st.camName}</h2>
    <div className="row" style={{ marginBottom: 8 }}>
      <button aria-label="Day before" disabled={idx >= days.length - 1} onClick={() => setDay(days[idx + 1].day)}>‹</button>
      <select aria-label="Day" value={st.day} onChange={e => setDay(e.target.value)}>
        {days.map(d => <option key={d.day} value={d.day}>{fmtDay(d.day)}{d.n ? ` · ${d.n} sightings` : ' · none'}</option>)}
      </select>
      <button aria-label="Day after" disabled={idx <= 0} onClick={() => setDay(days[idx - 1].day)}>›</button>
      <span className="seg">
        <button className={mode === 'heat' ? 'on' : ''} onClick={() => setMode('heat')}>Heat</button>
        <button className={mode === 'dots' ? 'on' : ''} onClick={() => setMode('dots')}>Dots by time</button>
      </span>
    </div>
    <p className="mut" style={{ margin: '0 0 8px' }}>
      {n ? <>Seen {n} times, about {dur(st.seen_s)} in view, from {hhmm(st.first)} to {hhmm(st.last)}.</>
        : st.days.length ? 'Not seen on this camera that day.' : 'No sightings recorded on this camera yet.'}
    </p>
    <div className="pic heat" style={{ aspectRatio: `${W} / ${H}` }}>
      {st.frame && noPic !== st.frame.file && <img src={`img?f=${enc(st.frame.file)}&w=1600`} alt="" draggable={false}
        onError={() => setNoPic(st.frame.file)} />}
      {mode === 'heat' && <canvas ref={cvRef} />}
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" style={{ pointerEvents: 'none' }}>
        {yard && O && <polygon className="ol" points={O.map(p => `${p[0] * W},${p[1] * H}`).join(' ')} />}
        {dots}
      </svg>
    </div>
    <div className="legend" style={{ marginTop: 8 }}>
      {mode === 'heat'
        ? <span>less time <i style={{ width: 120, background: HEAT_CSS }} /> more time</span>
        : <span>{DOT_FROM_H}:00 <i style={{ width: 120, background: 'linear-gradient(90deg,hsl(240,95%,55%),hsl(120,95%,55%),hsl(0,95%,55%))' }} /> {DOT_TO_H}:00</span>}
      {yard && O && <span><i style={{ background: '#ff4fd8' }} />pen walls</span>}
    </div>
  </>;
}

// ── Live ──────────────────────────────────────────────────────────────────────
function Live() {
  const { ov } = useApp();
  const [st, setSt] = useState(null);
  const load = useCallback(() => api('api/live').then(d => { setSt(d); return true; }).catch(() => false), []);
  usePoll('live', load, 10000);
  if (!st) return <><h2>Live</h2><p className="mut">Loading…</p></>;
  const ls = st.last_seen;
  return <>
    <h2>Live</h2>
    <div className="card"><h3>Last seen</h3>
      {ls ? <>
        <p><b>{PLACE[ls.place] || ls.place}</b> · {at(ls.ts)} ({ago(ls.ts)}) · {camName(ov, ls.camera)} · {(+ls.score).toFixed(2)} · detected by {ls.source}</p>
        <div style={{ maxWidth: 960 }}><Img src={`live?name=last.jpg&t=${Math.round(ls.ts)}`} style={{ width: '100%', borderRadius: 6 }} /></div>
      </> : <p className="mut">Not seen since detection started.</p>}
    </div>
    <div className="cards" style={{ marginTop: 12 }}>
      {Object.entries(st.cameras).map(([cam, c]) => {
        const isPool = ov && ov.cams[cam]?.role === 'pool';
        const pl = isPool && st.pool && st.pool.pool_cam === cam ? st.pool : null;
        return (
        <div className="card" key={cam}>
          <h3>{camName(ov, cam)}</h3>
          <p>{c.fresh ? <><span className="pill ok">{isPool ? 'Periodic (10m)' : 'Running'}</span> on {c.device || c.source}</> : c.model ? <span className="pill bad">Not running</span> : <span className="pill">No detector in use</span>}</p>
          {c.model ? <p className="mut">Detector: run {c.model.run}</p> : <p className="mut">Put a finished run in use under Training.</p>}
          {isPool && pl && pl.ellipse ? <p className="mut">Located at ({pl.ellipse[0]}%, {pl.ellipse[1]}%) · {(+pl.score).toFixed(2)}</p> : null}
          {c.ts ? <p className="mut">Last result {ago(c.ts)}{c.ms != null ? ` · ${(+c.ms).toFixed(0)} ms` : ''} · {c.seen ? (isPool ? 'pool located' : `seen, ${PLACE[c.place] || c.place}`) : 'not seen'}</p> : null}
          {c.local_running && <p className="mut">No training server is reporting, so this add-on is detecting.</p>}
          {c.local_error && <p className="err">{c.local_error}</p>}
        </div>
        );
      })}
    </div>
    <p className="mut" style={{ marginTop: 12 }}>The main detector is a training server (see Training servers). When it stops reporting, this add-on runs the same detector itself until it’s back.</p>
  </>;
}

// ── Training servers ──────────────────────────────────────────────────────────
function Servers() {
  const { ov, loadOv } = useApp();
  const [st, setSt] = useState(null);
  const [pending, setPending] = useState({});  // settings sent but not yet confirmed by a reload
  const load = useCallback(() => api('api/servers').then(d => { setSt(d); return true; }).catch(() => false), []);
  usePoll('servers', load, 10000);
  async function setting(id, body) {
    setPending(p => ({ ...p, [id]: { ...p[id], ...body } }));
    try { await api(`api/servers/${id}/settings`, body); await load(); loadOv(); } catch (e) { toast(e.message); }
    setPending(p => { const n = { ...p }; delete n[id]; return n; });
  }
  async function remove(id, name) {
    if (!confirm(`Remove ${name}? It stops getting work. To uninstall it there: systemctl disable --now tortoise-worker`)) return;
    try { await api(`api/servers/${id}/remove`, {}); load(); loadOv(); } catch (e) { toast(e.message); }
  }
  async function pair() { try { await api('api/servers/pair', {}); load(); } catch (e) { toast(e.message); } }
  const copy = () => navigator.clipboard.writeText(st.install).then(() => toast('Copied'), () => toast('Select the line and copy it'));
  if (!st) return <><h2>Training servers</h2><p className="mut">Loading…</p></>;
  return <>
    <h2>Training servers</h2>
    <div className="card"><h3>Add a training server</h3>
      <p className="mut">On a Linux machine with systemd and Python 3.10+ that can reach this Home Assistant (an NVIDIA GPU is used if it has one), run as root:</p>
      <pre style={{ userSelect: 'all' }}>{st.install}</pre>
      <div className="row"><button onClick={copy}>Copy</button><button onClick={pair}>New pairing code</button><span className="mut">This code works once, until {at(st.pair_expires)}.</span></div>
    </div>
    {st.servers.map(s => {
      const i = s.info || {}, set = { ...(s.settings || {}), ...(pending[s.id] || {}) }, gp = i.gpus || [], off = s.update_offer, det = i.detect || {};
      const ver = i.version === st.version ? 'up to date'
        : set.auto_update === false ? `${i.version} (updates off)`
        : i.update_error ? <span className="err">{i.version}; the update failed: {i.update_error}</span>
        : !s.online && off && off.at >= (s.last_seen || 0) - 60 ? <span className="err">sent {off.version} at {at(off.at)} and hasn't checked in since: see <code>journalctl -u tortoise-worker</code> on that machine</span>
        : `${i.version || '?'}: updating to ${st.version} when idle`;
      return (
        <div className="card" key={s.id}>
          <h3><Dot cls={s.online ? 'ok' : 'bad'} /> {s.name} {!s.online && <span className="pill bad">offline</span>}{st.main === s.id && <> <span className="pill ok">main detector</span></>}</h3>
          <p className="mut">{i.host || ''} · {i.cpus || '?'} CPUs · {gp.length ? gp.map(g => g.name).join(', ') : 'no GPU'}{i.arbiter ? ' · GPU arbiter' : ''} · last check-in {at(s.last_seen)}</p>
          <p>Version: {ver}</p>
          <p>Detection: <select value={set.detect || 'cpu'} onChange={e => setting(s.id, { detect: e.target.value })}>
            <option value="off">Off</option>
            <option value="cpu">CPU (OpenVINO)</option>
            <option value="gpu" disabled={!gp.length}>GPU (a free card; the CPU while someone else needs it)</option>
          </select></p>
          {Object.keys(det).length > 0 && <p className="mut">{Object.entries(det).map(([c, d], n) => <React.Fragment key={c}>{n > 0 && ' · '}{camName(ov, c)}: {d.device ? d.device + (d.ms != null ? `, ${(+d.ms).toFixed(0)} ms` : '') : 'starting'}{d.error && <> <span className="err">{d.error_at ? `${at(d.error_at)}: ` : ''}{d.error}</span></>}</React.Fragment>)}</p>}
          <p className="mut">Jobs running: {(i.jobs || []).length ? i.jobs.join(', ') : 'none'}</p>
          <div className="row">
            <label><input type="checkbox" checked={set.auto_update !== false} onChange={e => setting(s.id, { auto_update: e.target.checked })} /> Update from this add-on</label>
            <button onClick={() => remove(s.id, s.name)}>Remove</button>
          </div>
        </div>
      );
    })}
    {!st.servers.length && <p className="mut" style={{ marginTop: 12 }}>No training servers yet. Until one is added, this add-on detects by itself and nothing can train.</p>}
  </>;
}

// ── Background jobs ───────────────────────────────────────────────────────────
const JOB_INFO = {
  collect: 'Copies frames from Frigate every hour: frames every few seconds from each camera’s recordings (night-time yard frames only one per 5 min), plus frames and snapshots from Frigate events. Frigate keeps its recordings about a day, so anything not collected within a day is gone.',
  label: 'Hands batches of frames to a training server, which puts first boxes on them with OWLv2 (on a GPU only while nobody else is using one): the frame at each safety check’s moment, and Frigate’s event snapshots. A tiled second look follows for yard frames the first look was unsure about. The safety check’s answer and these boxes label each frame; where they disagree, it goes to Review.',
  pass: 'Runs the detector in use over the collected frames here in the add-on (Intel GPU, else CPU), hourly. Frames where it and the first pass disagree go to Review.',
};
function Jobs({ name }) {
  const { ov: o, setOv } = useApp();
  const [log, setLog] = useState(null);
  const loadLog = useCallback(() => api('api/jobs/' + name + '/log').then(j => { setLog(j.log || ''); return true; }).catch(() => false), [name]);
  usePoll('log:' + name, loadLog, 10000);
  const s = o.jobs[name];
  if (!s) return null;
  async function act(action) {
    if (action === 'off' && name === 'collect' && !confirm('Frigate keeps recordings about a day. Frames not collected in that time are gone. Turn collection off?')) return;
    try { setOv(await api(`api/jobs/${name}/${action}`, {})); setTimeout(loadLog, 1500); } catch (e) { toast(e.message); }
  }
  const [cls, t] = jobState(name, s), C = o.cams, all = camsOf(o);
  const rows = {
    collect: [['Frames kept', c => c.collected], ['Collected in the last 24 h', c => c.collected_24h], ['Newest frame', c => at(c.newest)]],
    label: [['Frames with first boxes', c => c.counts.boxed || 0], ['Waiting for first boxes', c => c.waiting_first_pass], ['Sent to Review, not answered', c => c.counts.to_review || 0]],
    pass: [['Detector in use', c => c.model ? 'run ' + c.model.run : 'none'], ['Frames not yet checked', (c, cam) => c.model ? ((s.waiting || {})[cam] ?? '—') : '—']],
  }[name];
  let state;
  if (name === 'label') {
    const j = s.job, p = s.progress || {};
    state = !j ? <p className="mut">No batch yet.</p>
      : j.status === 'running' ? <p><span className="pill acc">Running</span> on a training server{p.total ? `: ${p.done} of ${p.total} frames, ${p.device === 'cpu' ? 'CPU' : 'GPU ' + p.device}, ${p.per_frame_s} s a frame` : ''}</p>
      : j.status === 'queued' ? <p><span className="pill acc">Waiting</span> for a training server to take the batch</p>
      : <p className="mut">Last batch {j.status}{j.finished ? ' ' + at(j.finished) : ''}</p>;
  } else {
    const took = !s.running && s.last_start && s.last_end && s.last_end >= s.last_start ? dur(s.last_end - s.last_start) : '';
    const failed = s.last_ok === false || !!s.error;
    state = <>
      {s.running ? <><p><span className="pill acc">Running now</span></p>{s.last_start ? <p className="mut">Started {at(s.last_start)}</p> : null}</>
        : s.last_end ? <><p>Finished {at(s.last_end)}{took ? ` · took ${took}` : ''}</p><p className={failed ? 'err' : 'mut'}>{failed ? 'Failed: ' + (s.error || 'see the log') : 'Succeeded'}</p></>
        : <p className="mut">Not run since the add-on started</p>}
      {name === 'pass' && s.device ? <p className="mut">On {s.device}</p> : null}
    </>;
  }
  return <>
    <h2>{JOBS[name]} <span className={'pill ' + (cls === 'ok' ? 'ok' : cls === 'bad' ? 'bad' : 'acc')} style={{ verticalAlign: 'middle' }}>{t}</span></h2>
    <p className="mut" style={{ maxWidth: 800, marginTop: 0 }}>{JOB_INFO[name]}</p>
    <div className="row" style={{ margin: '12px 0 16px' }}>
      <button onClick={() => act(s.on ? 'off' : 'on')}>{s.on ? 'Turn off' : 'Turn on'}</button>
      {name !== 'label' && !s.running && <button onClick={() => act('run')}>Run now</button>}
    </div>
    <div className="cards">
      <div className="card"><h3>Schedule</h3>
        <p>{!s.on ? 'Off — not scheduled' : name === 'label' ? 'A batch whenever frames are waiting and a server is free' : 'Hourly'}</p>
        {s.on && s.next ? <p className="mut">Next run {at(s.next)}</p> : null}
      </div>
      <div className="card"><h3>Now</h3>{state}</div>
      <div className="card"><h3>By camera</h3>
        <table className="kv"><tbody>
          <tr><th />{all.map(c => <th key={c}>{camName(o, c)}</th>)}</tr>
          {rows.map(([l, f]) => <tr key={l}><td>{l}</td>{all.map(c => <td key={c}>{f(C[c], c)}</td>)}</tr>)}
        </tbody></table>
      </div>
    </div>
    <h3 style={{ margin: '20px 0 6px' }}>Log</h3>
    <pre style={{ maxHeight: '60vh' }}>{log == null ? 'Loading…' : log || '(nothing logged since the add-on started)'}</pre>
  </>;
}

// ── Storage ───────────────────────────────────────────────────────────────────
function Storage() {
  const [st, setSt] = useState(null);
  const [err, setErr] = useState('');
  useEffect(() => { api('api/storage').then(setSt).catch(e => setErr(e.message)); }, []);
  if (err) return <><h2>Storage</h2><div className="card"><p className="err">Couldn't load: {err}</p></div></>;
  if (!st) return <><h2>Storage</h2><p className="mut">Loading…</p></>;
  const s = st.state || {}, gb = b => b == null ? '—' : (b / 1e9).toFixed(1) + ' GB';
  return <>
    <h2>Storage</h2>
    <div className="cards">
      <div className="card"><h3>Disk</h3>
        <p><b>{s.used_percent ?? '—'}%</b> used · {gb(s.free)} free of {gb(s.total)}</p>
        <div style={{ height: 10, borderRadius: 5, background: 'var(--btn)', overflow: 'hidden' }}>
          <div style={{ height: '100%', width: `${s.used_percent || 0}%`, background: (s.used_percent || 0) >= st.limit ? 'var(--bad)' : 'var(--acc)' }} />
        </div>
        <p className="mut">Frames here: {st.frames} ({gb(s.ours)}) · never deleted: {st.protected} (answered in Review or used by a run)</p>
        {s.collection_paused && <p className="err">Collection is paused: the disk is over the limit even after deleting everything that can be lost.</p>}
      </div>
      <div className="card"><h3>At {st.limit}% full</h3>
        <p className="mut">The oldest of these go first, a kind at a time, until the disk is 1% under:</p>
        <ol style={{ margin: '4px 0 0 18px', padding: 0 }}>
          <li>frames nothing uses: no safety check labels them and Review doesn’t ask about them (frames that never got first boxes, after 7 days)</li>
          <li>safety-check frames without him, unused by any run</li>
          <li>frames Review asks about that you haven’t answered</li>
          <li>safety-check frames with him, unused by any run</li>
          <li>detection history older than 90 days</li>
        </ol>
      </div>
    </div>
    <div className="card" style={{ marginTop: 12 }}><h3>Deleted</h3>
      {st.deletions.length
        ? <table className="kv"><tbody><tr><th>When</th><th>What</th><th>Frames</th><th>Space</th></tr>
          {st.deletions.map((d, i) => <tr key={i}><td>{at(d.at)}</td><td>{d.tier}</td><td>{d.files}</td><td>{gb(d.bytes)}</td></tr>)}</tbody></table>
        : <p className="mut">Nothing so far.</p>}
    </div>
  </>;
}

// ── App ───────────────────────────────────────────────────────────────────────
function Page({ route }) {
  const { page, arg } = route;
  if (page === 'review') return <Review key={arg + ':' + (route.params?.first || '') + ':' + (route.params?.cls || '')} cam={arg} first={route.params?.first || ''} cls={route.params?.cls || ''} />;
  if (page === 'dataset') return <Dataset key={arg} cam={arg} />;
  if (page === 'outline') return <Outline />;
  if (page === 'training') return <Training key={arg} focus={arg ? +arg : null} />;
  if (page === 'results') return <Results key={arg} cam={arg} />;
  if (page === 'heatmap') return <Heatmap key={arg} cam={arg} />;
  if (page === 'live') return <Live />;
  if (page === 'servers') return <Servers />;
  if (page === 'jobs') return JOBS[arg] ? <Jobs key={arg} name={arg} /> : null;
  if (page === 'storage') return <Storage />;
  return null;
}

function ConnectionBanner() {
  return <div className="conn-banner">Lost contact with the add-on — retrying. Showing what it last reported at {new Date(conn.lastOkAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}.</div>;
}

function App() {
  const route = useRoute();
  const [ov, setOv] = useState(null);
  const [revCounts, setRevCounts] = useState(null);
  const [drawer, setDrawer] = useState(false);
  const runsOwnedRef = useRef(false);
  const syncRuns = useCallback(runs => {
    if (!runs) return;
    const slim = r => ({ id: r.id, camera: r.camera, status: r.status, device: (r.config && r.config.device) || 'cpu', progress: r.progress || null });
    setOv(o => o ? ({
      ...o,
      runs: {
        proposed: runs.filter(r => r.status === 'proposed').map(slim),
        approved: runs.filter(r => r.status === 'approved').map(slim),
        running: runs.filter(r => r.status === 'running').map(slim),
      },
    }) : o);
  }, []);
  const loadOv = useCallback(() => api('api/overview').then(o => {
    setOv(prev => (prev && runsOwnedRef.current) ? { ...o, runs: prev.runs } : o);
    setRevCounts(null);
    return true;
  }).catch(() => false), []);
  const hasActiveRun = !!(ov && ov.runs && ((ov.runs.approved || []).length + (ov.runs.running || []).length) > 0);
  usePoll('overview', loadOv, (hasActiveRun && route.page !== 'training') ? 3000 : 10000);
  useEffect(() => { if (route.page === 'jobs' && !JOBS[route.arg]) location.replace('#jobs/collect'); }, [route]);
  useEffect(() => setDrawer(false), [route]);
  const lost = useConnectionLost();
  const { resuming } = usePageState();
  const ctx = useMemo(() => ({ ov, setOv, loadOv, syncRuns, runsOwnedRef, revCounts, setRevCounts }), [ov, loadOv, syncRuns, revCounts]);
  return (
    <Ctx.Provider value={ctx}>
      <div className={'app' + (drawer ? ' drawer' : '')}>
        <aside><div className="brand">Tortoise Monitor</div>{ov && <Nav route={route} onPick={() => setDrawer(false)} />}</aside>
        <div className="scrim" onClick={() => setDrawer(false)} />
        <div className="content">
          <div className="topbar"><button aria-label="Menu" onClick={() => setDrawer(d => !d)}>☰</button><b>{route.page === 'jobs' ? JOBS[route.arg] : PAGES[route.page]}</b></div>
          {lost && <ConnectionBanner />}
          <main className={lost || resuming ? 'stale' : ''}>
            {ov ? <Page route={route} /> : <p className="mut">{lost ? 'Waiting for the add-on…' : 'Loading…'}</p>}
          </main>
        </div>
      </div>
      <Toast />
    </Ctx.Provider>
  );
}

createRoot(document.getElementById('root')).render(<App />);
