'use strict';
const root = document.documentElement, $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
root.classList.toggle('phone', Math.min(screen.width, screen.height) < 600);
const stage = $('main'), data = JSON.parse($('#data').textContent);
let scale = 1;
function fit() {
  scale = Math.min(innerWidth / 1280, innerHeight / 720) || 1;
  stage.style.transform = `translate(${(innerWidth - 1280 * scale) / 2}px, ${(innerHeight - 720 * scale) / 2}px) scale(${scale})`;
}
addEventListener('resize', fit); fit();

/** Runs once the slide is really on screen: the player may load it in the background. */
function whenSeen(run) {
  const eye = new IntersectionObserver((e) => { if (e.some((x) => x.isIntersecting)) { eye.disconnect(); run(); } }, { threshold: 0.4 });
  eye.observe(stage);
}

/** Shows any second of a film without letting jumps pile up. */
function seeker(video) {
  let want = null;
  const go = () => { if (want !== null && !video.seeking && video.readyState) { const t = want; want = null; if (Math.abs(video.currentTime - t) > 0.012) video.currentTime = t; } };
  video.addEventListener('seeked', go);
  video.addEventListener('loadeddata', go);
  return (t) => { want = clamp(t, 0, (video.duration || 1e6) - 0.02); go(); };
}

// ---------- the year in the border: drag it, tap a plant ----------
function year() {
  const video = $('video'), seek = seeker(video), { from, to, moments, plants, zoom } = data, span = to - from;
  const head = $('h1'), line = $('.says p'), drag = $('.drag'), fill = $('.track i'), letters = $$('.track li'), tag = $('.name');
  let t = data.start ?? from, raf = 0, touched = false;
  const second = (m) => ((m % 12 + 12) % 12) * data.perMonth + 0.02;

  function words() {
    const m = Math.floor(((t % 12) + 12) % 12);
    head.textContent = moments ? moments.findLast((x) => t >= x.at - 0.001)?.text ?? moments[0].text : MONTHS[m];
    letters.forEach((l) => l.classList.toggle('now', Number(l.dataset.m) === m));
    fill.style.transform = `scaleX(${clamp((t - from) / span, 0, 1)})`;
    drag.setAttribute('aria-valuenow', (t - from).toFixed(1));
    drag.setAttribute('aria-valuetext', MONTHS[m]);
  }
  function show(m) { t = clamp(m, from, to - 0.02); seek(second(t)); words(); }
  function hush() { cancelAnimationFrame(raf); raf = 0; video.pause(); }
  function hint(text) { line.textContent = text; }

  /** Plays by the clock, so a season may run across New Year. */
  function play(until, speed, done) {
    hush();
    const began = performance.now(), t0 = t;
    const step = (now) => {
      const m = t0 + (now - began) / 1000 * speed;
      show(m);
      if (m < until) raf = requestAnimationFrame(step); else done?.();
    };
    raf = requestAnimationFrame(step);
  }

  const alive = (p, m) => { const x = ((m % 12) + 12) % 12; return [x, x + 12].some((y) => y >= p.seen[0] && y <= p.seen[1]); };
  function name(x, y) {
    let best = null, near = root.classList.contains('phone') ? 230 : 130;
    for (const p of plants) if (alive(p, t)) for (const s of p.spots) {
      const sx = zoom ? 640 + (s[0] - 640) * zoom : s[0], sy = zoom ? 633.6 + (s[1] - 633.6) * zoom : s[1];
      const d = Math.hypot(sx - x, (sy - y) * 0.8);
      if (d < near) { near = d; best = [p, sx, sy]; }
    }
    if (!best) { tag.hidden = true; return; }
    const [p, sx, sy] = best;
    tag.innerHTML = '<b></b><span></span>';
    tag.firstChild.textContent = p.name; tag.lastChild.textContent = p.note; tag.lastChild.hidden = !p.note;
    tag.hidden = false;
    const w = tag.offsetWidth, h = tag.offsetHeight, left = clamp(sx - w / 2, 16, 1264 - w);
    const over = clamp(sy - h - 46, 8, 640), box = stage.getBoundingClientRect();
    // where the month stands, the label hangs below the flower instead
    const hides = [head, line].some((el) => { const r = el.getBoundingClientRect(); return r.width && left < (r.right - box.left) / scale + 12 && left + w > (r.left - box.left) / scale - 12 && over < (r.bottom - box.top) / scale + 8; });
    tag.classList.toggle('under', hides);
    tag.style.left = `${left}px`; tag.style.top = `${hides ? sy + 46 : over}px`;
    tag.style.setProperty('--foot', `${clamp(sx - left, 12, w - 12)}px`);
  }

  let down = null;
  drag.addEventListener('pointerdown', (e) => { if (e.button) return; hush(); down = { x: e.clientX, y: e.clientY, t, moved: false }; try { drag.setPointerCapture(e.pointerId); } catch { /* gone already */ } });
  drag.addEventListener('pointermove', (e) => {
    if (!down) return;
    const dx = (e.clientX - down.x) / scale;
    if (!down.moved && Math.abs(dx) < 14) return;
    if (!down.moved) { down.moved = true; tag.hidden = true; if (!touched) { touched = true; hint('Tap a plant.'); } }
    show(down.t + dx / 1160 * span);
  });
  const up = (e) => {
    if (!down) return;
    const box = stage.getBoundingClientRect(), tapped = !down.moved && e.type === 'pointerup';
    down = null;
    if (tapped) { name((e.clientX - box.left) / scale, (e.clientY - box.top) / scale); if (!tag.hidden && touched) hint(''); }
  };
  drag.addEventListener('pointerup', up); drag.addEventListener('pointercancel', up);
  drag.addEventListener('keydown', (e) => {
    const by = { ArrowRight: 0.25, ArrowUp: 0.25, ArrowLeft: -0.25, ArrowDown: -0.25, PageUp: 1, PageDown: -1, Home: -99, End: 99 }[e.key];
    if (by === undefined) return;
    e.preventDefault(); hush(); tag.hidden = true; show(t + by);
  });
  whenSeen(() => {
    if (calm) { show(t); return hint('Drag the picture.'); }
    show(from);
    play(data.rest ?? to, data.speed, () => hint('Drag the picture.'));
  });
}

// ---------- three plants share one place ----------
function relay() {
  const video = $('video'), seek = seeker(video), buttons = $$('.steps button'), shade = $('.shade'), line = $('h1');
  let raf = 0, m = data.steps[0].month;
  function to(i, quick) {
    cancelAnimationFrame(raf);
    buttons.forEach((b, n) => b.toggleAttribute('aria-current', n === i));
    const s = data.steps[i], a = m, began = performance.now(), long = quick || calm ? 1 : 1100 + Math.abs(s.month - a) * 420;
    shade.classList.remove('on');
    line.textContent = s.text;
    const step = (now) => {
      const k = clamp((now - began) / long, 0, 1), e = k * k * (3 - 2 * k);
      m = a + (s.month - a) * e;
      seek(m * data.perMonth + 0.02);
      if (k < 1) { raf = requestAnimationFrame(step); return; }
      shade.style.background = `radial-gradient(ellipse ${s.r[0]}px ${s.r[1]}px at ${s.at[0]}px ${s.at[1]}px, transparent 72%, rgb(30 19 11 / .62) 100%)`;
      shade.classList.add('on');
    };
    raf = requestAnimationFrame(step);
  }
  buttons.forEach((b, i) => b.addEventListener('click', () => to(i)));
  whenSeen(() => to(0, true));
}

// ---------- a film with chapters; tap it to stop and go ----------
function film() {
  const video = $('video'), steps = $$('.steps button'), big = $('.big'), head = $('.says'), { chapters, seconds } = data;
  const end = (i) => chapters[i + 1]?.at ?? seconds;
  let now = -1;
  function draw() {
    const t = video.currentTime, i = Math.max(0, chapters.findLastIndex((c) => t >= c.at - 0.02));
    steps.forEach((b, n) => b.style.setProperty('--done', n < i ? 1 : n > i ? 0 : clamp((t - chapters[i].at) / (end(i) - chapters[i].at), 0, 1).toFixed(3)));
    if (i !== now) { now = i; big.textContent = chapters[i].word; steps.forEach((b, n) => b.toggleAttribute('aria-current', n === i)); }
    if (!video.paused && !video.ended) requestAnimationFrame(draw);
  }
  const go = () => video.play().catch(() => {});
  video.addEventListener('play', () => { head.hidden = true; big.hidden = false; draw(); });
  video.addEventListener('seeked', draw);
  steps.forEach((b, i) => b.addEventListener('click', () => { head.hidden = true; big.hidden = false; video.currentTime = chapters[i].at + 0.03; go(); }));
  $('.tap').addEventListener('click', () => { if (video.paused || video.ended) go(); else video.pause(); });
  whenSeen(() => { if (!calm) setTimeout(go, 1500); });
}

// ---------- walk along the border: dragging moves you ----------
function walk() {
  const video = $('video'), seek = seeker(video), drag = $('.drag'), head = $('h1'), line = $('.says p'), fill = $('.track i');
  let k = 0, raf = 0, down = null;
  function show(x) {
    k = clamp(x, 0, 1);
    seek(k * data.seconds);
    head.textContent = data.moments.findLast((m) => k >= m.at).text;
    fill.style.transform = `scaleX(${k})`;
    drag.setAttribute('aria-valuenow', Math.round(k * 100));
  }
  const stop = () => { cancelAnimationFrame(raf); };
  drag.addEventListener('pointerdown', (e) => { if (e.button) return; stop(); down = { x: e.clientX, k }; line.textContent = ''; try { drag.setPointerCapture(e.pointerId); } catch { /* gone already */ } });
  // The picture is pulled like a cloth: to the left means onward.
  drag.addEventListener('pointermove', (e) => { if (down) show(down.k - (e.clientX - down.x) / scale / 1500); });
  for (const n of ['pointerup', 'pointercancel']) drag.addEventListener(n, () => { down = null; });
  drag.addEventListener('keydown', (e) => { const by = { ArrowRight: 0.05, ArrowLeft: -0.05, Home: -1, End: 1 }[e.key]; if (by === undefined) return; e.preventDefault(); stop(); show(k + by); });
  whenSeen(() => {
    show(0);
    if (calm) { line.textContent = 'Drag the picture.'; return; }
    const began = performance.now();
    const step = (now) => { const x = (now - began) / 1000 / data.seconds; show(x); if (x < 1) raf = requestAnimationFrame(step); else line.textContent = 'Drag to walk back.'; };
    raf = requestAnimationFrame(step);
  });
}

// ---------- the night of the first frost ----------
function frost() {
  const drag = $('.drag');
  let x = 60, raf = 0;
  const show = (v) => { x = clamp(v, 2, 98); stage.style.setProperty('--x', `${x}%`); drag.setAttribute('aria-valuenow', Math.round(x)); };
  const at = (e) => (e.clientX - stage.getBoundingClientRect().left) / scale / 12.8;
  let down = false;
  drag.addEventListener('pointerdown', (e) => { if (e.button) return; cancelAnimationFrame(raf); down = true; show(at(e)); try { drag.setPointerCapture(e.pointerId); } catch { /* gone already */ } });
  drag.addEventListener('pointermove', (e) => { if (down) show(at(e)); });
  for (const n of ['pointerup', 'pointercancel']) drag.addEventListener(n, () => { down = false; });
  drag.addEventListener('keydown', (e) => { const by = { ArrowRight: 5, ArrowLeft: -5, Home: -100, End: 100 }[e.key]; if (by === undefined) return; e.preventDefault(); cancelAnimationFrame(raf); show(x + by); });
  show(calm ? 50 : 96);
  if (!calm) whenSeen(() => { const began = performance.now() + 900; const step = (now) => { const k = clamp((now - began) / 2600, 0, 1); show(96 - 46 * (k * k * (3 - 2 * k))); if (k < 1) raf = requestAnimationFrame(step); }; raf = requestAnimationFrame(step); });
}

// ---------- a real gardener, from YouTube, only after a tap ----------
function real() {
  $('.go').addEventListener('click', () => {
    const frame = document.createElement('iframe');
    frame.title = data.title;
    frame.allow = 'autoplay; encrypted-media; fullscreen; picture-in-picture';
    frame.allowFullscreen = true;
    frame.referrerPolicy = 'strict-origin-when-cross-origin';
    frame.src = `https://www.youtube-nocookie.com/embed/${data.id}?playsinline=1&rel=0&autoplay=1&start=${data.start}&end=${data.end}`;
    $('.screen').hidden = false;
    $('.screen').append(frame);
  });
}

// ---------- one flower: turn it, look into its tunnel, send a bee ----------
function flower() {
  const video = $('video'), seek = seeker(video), drag = $('.drag'), head = $('h1'), line = $('.says p'), buttons = $$('.steps button');
  const { turn, open, shut, end, stops } = data, title = head.textContent; // picture 0, turn, shut and end all show the flower at rest
  let f = 0, raf = 0, next = null, down = null;
  const say = (text, hint = '') => { head.textContent = text; line.textContent = hint; };
  const mark = (i) => buttons.forEach((b, n) => b.toggleAttribute('aria-current', n === i));
  function show(x) {
    f = x;
    seek((Math.round(x) + 0.5) / data.fps);
    const angle = x < turn ? Math.round(x / turn * 360) % 360 : 0;
    drag.setAttribute('aria-valuenow', angle);
    drag.setAttribute('aria-valuetext', `${angle} degrees`);
  }
  const round = (x) => show((x % turn + turn) % turn);
  function run(to, ms, done, soft) {
    cancelAnimationFrame(raf);
    if (calm || ms <= 0) { show(to); done?.(); return; }
    const a = f, began = performance.now();
    const step = (now) => {
      const k = clamp((now - began) / ms, 0, 1);
      show(a + (to - a) * (soft ? k * k * (3 - 2 * k) : k));
      if (k < 1) raf = requestAnimationFrame(step); else done?.();
    };
    raf = requestAnimationFrame(step);
  }
  const film = (to, done, speed = 1) => run(to, Math.abs(to - f) / data.fps * 1000 / speed, done);

  /** Back to rest from wherever the flower is: turn on, close the tunnel or let the bee fly off. */
  function rest(then) {
    next = null;
    const done = () => { show(0); then?.(); };
    if (f < turn) { const to = f < turn / 2 ? 0 : turn; run(to, f ? 300 + Math.abs(to - f) * 14 : 0, done, true); }
    else if (f < open) film(turn, done, 2);
    else if (f <= shut) film(shut, done, 1.5);
    else film(end, done, 6);
  }
  function spin() { run(turn, 6000, () => { show(0); say(title, 'Drag to turn it.'); }, true); }
  function fly(i) {
    const stop = stops[i];
    next = null; line.textContent = '';
    if (!stop) say(data.away);
    film(stop ? stop.at : end, () => {
      if (!stop) { show(0); mark(0); return; }
      say(stop.text, 'Tap to go on.');
      next = () => fly(i + 1);
    });
  }
  buttons[0].addEventListener('click', () => { mark(0); say(title); rest(spin); });
  buttons[1].addEventListener('click', () => { mark(1); say(data.inside); rest(() => { show(turn); film(open); }); });
  buttons[2].addEventListener('click', () => {
    if (next) return next();
    mark(2); say(data.coming); rest(() => { show(shut + 1); fly(0); });
  });

  drag.addEventListener('pointerdown', (e) => { if (e.button) return; down = { x: e.clientX, f: 0, moved: false, late: false }; try { drag.setPointerCapture(e.pointerId); } catch { /* gone already */ } });
  drag.addEventListener('pointermove', (e) => {
    if (!down || (!down.moved && Math.abs(e.clientX - down.x) / scale < 14)) return;
    if (!down.moved) {
      down.moved = true; mark(0); say(title);
      const mine = down;
      if (f < turn) { cancelAnimationFrame(raf); next = null; mine.f = f; mine.x = e.clientX; }
      else { mine.late = true; rest(() => { mine.late = false; mine.x = mine.now; }); }
    }
    down.now = e.clientX;
    if (!down.late) round(down.f + data.way * (e.clientX - down.x) / scale / 1100 * turn);
  });
  drag.addEventListener('pointerup', () => { if (down && !down.moved) next?.(); down = null; });
  drag.addEventListener('pointercancel', () => { down = null; });
  drag.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); next?.(); return; }
    const by = { ArrowRight: 5, ArrowUp: 5, ArrowLeft: -5, ArrowDown: -5, Home: 0 }[e.key];
    if (by === undefined) return;
    e.preventDefault(); mark(0); say(title);
    if (f >= turn) rest(() => round(by)); else { cancelAnimationFrame(raf); round(by ? f + data.way * by : 0); }
  });
  whenSeen(() => { if (calm) { show(0); say(title, 'Drag to turn it.'); } else spin(); });
}

// ---------- a short film under your finger, with words at certain places ----------
function scrub() {
  const video = $('video'), seek = seeker(video), drag = $('.drag'), head = $('h1'), line = $('.says p'), fill = $('.track i');
  let k = 0, raf = 0, pause = 0, down = null;
  function show(x) {
    k = clamp(x, 0, 1);
    seek((Math.round(k * data.last) + 0.5) / data.fps);
    const { text } = data.moments.findLast((m) => k >= m.at);
    if (head.textContent !== text) head.textContent = text;
    fill.style.transform = `scaleX(${k})`;
    drag.setAttribute('aria-valuenow', Math.round(k * 100));
    drag.setAttribute('aria-valuetext', text);
  }
  function stop() { cancelAnimationFrame(raf); clearTimeout(pause); line.textContent = ''; }
  function tour([to, ...more]) {
    if (to === undefined) { line.textContent = data.hint; return; }
    const a = k, ms = Math.abs(to - a) * data.seconds * 1000, began = performance.now();
    const step = (now) => {
      const p = clamp((now - began) / ms, 0, 1);
      show(a + (to - a) * p * p * (3 - 2 * p));
      if (p < 1) raf = requestAnimationFrame(step); else pause = setTimeout(() => tour(more), 700);
    };
    raf = requestAnimationFrame(step);
  }
  drag.addEventListener('pointerdown', (e) => { if (e.button) return; stop(); down = { x: e.clientX, y: e.clientY, k }; try { drag.setPointerCapture(e.pointerId); } catch { /* gone already */ } });
  drag.addEventListener('pointermove', (e) => { if (down) show(down.k + ((e.clientX - down.x) / 1160 + (data.down ? (e.clientY - down.y) / 460 : 0)) / scale); });
  for (const n of ['pointerup', 'pointercancel']) drag.addEventListener(n, () => { down = null; });
  drag.addEventListener('keydown', (e) => {
    const by = { ArrowRight: 0.05, ArrowDown: data.down ? 0.05 : -0.05, ArrowLeft: -0.05, ArrowUp: data.down ? -0.05 : 0.05, Home: -1, End: 1 }[e.key];
    if (by === undefined) return;
    e.preventDefault(); stop(); show(k + by);
  });
  whenSeen(() => { show(0); if (calm) line.textContent = data.hint; else tour(data.tour); });
}

// ---------- old pictures with a twist: a tap turns one over ----------
function stories() {
  const cards = $$('.card');
  root.classList.add('live');
  const turn = (card, on) => { card.classList.toggle('open', on); card.setAttribute('aria-expanded', on); cards.forEach((c) => { c.inert = on && c !== card; }); };
  cards.forEach((c) => { turn(c, false); c.addEventListener('click', () => turn(c, !c.classList.contains('open'))); });
  addEventListener('keydown', (e) => { const card = $('.card.open'); if (e.key === 'Escape' && card) turn(card, false); });
}

({ year, relay, film, walk, frost, real, flower, scrub, stories })[stage.dataset.kind]();
