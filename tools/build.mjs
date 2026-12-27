// Writes slides, narration, film indexes, speech, quizzes, module pages, FAKTEN table and the mapping: node tools/build.mjs
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = join(dirname(fileURLToPath(import.meta.url)), '..');
const read = (p) => JSON.parse(readFileSync(join(repo, p), 'utf8'));
const write = (p, text) => { mkdirSync(dirname(join(repo, p)), { recursive: true }); writeFileSync(join(repo, p), text); };
const plants = read('data/plants.json'), films = read('data/films.json'), modules = read('data/modules.json');
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const json = (o) => JSON.stringify(o).replace(/</g, '\\u003c');
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

// The camera of tools/blender/scene.py, so that a tap finds its plant in the picture.
const eye = [1.75, -8.6, 2.55], target = [0.03, 0.05, 0.385], lens = 56, sensor = 36;
const sub = (a, b) => a.map((x, i) => x - b[i]), dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a); return a.map((x) => x / l); };
const ahead = unit(sub(target, eye)), right = unit(cross(ahead, [0, 0, 1])), above = cross(right, ahead);
const project = (p) => { const d = sub(p, eye), z = dot(d, ahead), k = lens / sensor * 1280 / z; return [Math.round(640 + dot(d, right) * k), Math.round(360 - dot(d, above) * k)]; };
const FRONT = -0.75; // the cut face, where the bulbs show
const inPicture = plants.flatMap(({ name, note, seen, spots, bulbs, deep }) => [{ name, note, seen, spots: spots.map(project) },
  ...(bulbs ? [{ name: `${name} bulb`, note, seen: [0, 12], spots: bulbs.map((x) => project([x, FRONT, -deep])) }] : [])]);

const PER_MONTH = 2; // seconds of film
const page = (kind, title, data, body, cls = '') => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>${esc(title)}</title>
<link rel="stylesheet" href="../../../shared/border.css">
</head>
<body>
<main data-kind="${kind}" class="${cls || kind}">
<script type="application/json" id="data">${json(data)}</script>
${body}
</main>
<script src="../../../shared/year.js"></script>
</body>
</html>
`;
const says = (title, text = '') => `<div class="says"><h1>${esc(title)}</h1><p role="status">${esc(text)}</p></div>`;
const video = (src, poster, more = '') => `<video src="../../../${src}" poster="../../../${poster}" muted playsinline preload="auto" ${more}aria-hidden="true" tabindex="-1"></video>`;
const slider = (label, max, extra = '') => `<div class="drag" role="slider" tabindex="0" aria-label="${esc(label)}" aria-valuemin="0" aria-valuemax="${max}" aria-valuenow="0"></div>`;
const filmData = (f) => ({ seconds: f.seconds, chapters: f.chapters.map((c) => ({ at: c.at / films.fps, word: c.word })) });

const slides = {
  year: (s) => {
    const list = Array.from({ length: Math.ceil(s.to) - Math.floor(s.from) }, (_, i) => (Math.floor(s.from) + i) % 12);
    return page('year', s.title, { from: s.from, to: s.to, rest: s.rest, start: s.start, speed: s.speed, perMonth: PER_MONTH, moments: s.moments, zoom: s.below ? 1.62 : 0, plants: inPicture },
      `${video('shared/year.mp4', s.poster)}
${says(s.title)}
${slider('Move through the months', s.to - s.from)}
<p class="name" hidden></p>
<div class="track" aria-hidden="true"><ol>${s.letters === false ? '' : list.map((m) => `<li data-m="${m}">${list.length > 6 ? MONTHS[m][0] : MONTHS[m]}</li>`).join('')}</ol><i></i></div>`, s.below ? 'year below' : 'year');
  },
  relay: (s) => page('relay', s.title, { perMonth: PER_MONTH, steps: s.steps.map((x) => ({ month: x.month, text: x.text, at: project(x.at), r: x.r })) },
    `${video('shared/year.mp4', s.poster)}
<div class="shade"></div>
${says(s.steps[0].text)}
<div class="steps">${s.steps.map((x) => `<button type="button">${esc(x.name)}<small>${esc(MONTHS[Math.floor(x.month)])}</small></button>`).join('')}</div>`),
  film: (s) => { const f = films[s.film]; return page('film', f.title, filmData(f),
    `${video(f.file, s.poster)}
<button class="tap" type="button" aria-label="Play or pause"></button>
${says(f.head)}
<h1 class="big" role="status" hidden></h1>
<div class="steps">${f.chapters.map((c) => `<button type="button" aria-label="${esc(c.word)}"></button>`).join('')}</div>`, s.words ? `film ${s.words}` : ''); },
  walk: (s) => page('walk', s.title, { seconds: s.seconds, moments: s.moments },
    `${video('shared/walk.mp4', s.poster)}
${says(s.title)}
${slider('Walk along the border', 100)}
<div class="track" aria-hidden="true"><i></i></div>`),
  flower: (s) => page('flower', s.title, { fps: films.fps, turn: s.turn, way: s.way, open: s.open, shut: s.shut, end: s.end, inside: s.inside, coming: s.coming, stops: s.stops, away: s.away },
    `${video('shared/iris.mp4', s.poster)}
${says(s.title)}
${slider('Turn the flower', 359)}
<div class="steps"><button type="button" aria-current="true">Turn it</button><button type="button">Look inside</button><button type="button">Send a bee</button></div>`),
  scrub: (s) => page('scrub', s.title, { fps: films.fps, last: s.last, seconds: s.seconds, tour: s.tour, down: s.down, hint: s.hint, moments: s.moments },
    `${video(s.film, s.poster)}
${says(s.title)}
${s.label ? `<p class="side" style="right:44px">${esc(s.label)}</p>\n` : ''}${slider(s.drag, 100)}
<div class="track" aria-hidden="true"><i></i></div>`, s.down ? 'scrub down' : 'scrub'),
  stories: (s) => page('stories', s.title, {},
    `${says(s.title)}
${s.list.map((x) => { const picture = (alt) => (x.image ? `<img src="../../../${x.image}" alt="${esc(alt)}">` : '<i class="blank"></i>');
      return `<button class="card" type="button"><span class="turn"><span class="front">${x.last ? '' : picture(x.alt)}<b>${esc(x.name)}</b></span><span class="back">${x.last ? '' : picture('')}<span><b>${esc(x.twist)}</b> ${esc(x.text)}</span></span></span></button>`; }).join('\n')}`),
  frost: (s) => page('frost', s.title, {},
    `<img class="still" src="../../../${s.before}" alt="${esc(s.beforeAlt)}">
<img class="still cut" src="../../../${s.after}" alt="${esc(s.afterAlt)}">
${says(s.title)}
<div class="bar"></div>
<p class="side" style="left:44px">Evening</p><p class="side" style="right:44px">Morning</p>
${slider('Slide between evening and morning', 100)}`).replace('class="frost"', 'class="frost" style="--x:50%"'),
  real: (s) => page('real', s.title, { id: s.yt, title: s.film, start: s.start, end: s.end },
    `<img class="still" src="../../../${s.poster}" alt="">
${says(s.title, s.text)}
<button class="go" type="button" style="position:absolute;left:44px;top:272px">Play</button>
<p class="credit">Film: <a href="https://www.youtube.com/watch?v=${s.yt}" target="_blank" rel="noopener">${esc(s.film)}</a> by ${esc(s.by)}, on YouTube, in German.</p>
<div class="screen" hidden></div>`)
};

const clock = (t) => { const ms = Math.round(t * 1000); return `${String(Math.floor(ms / 3600000)).padStart(2, '0')}:${String(Math.floor(ms / 60000) % 60).padStart(2, '0')}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}.${String(ms % 1000).padStart(3, '0')}`; };
for (const [id, f] of Object.entries(films)) {
  if (!f.chapters) continue;
  const end = (i) => (f.chapters[i + 1] ? f.chapters[i + 1].at / films.fps : f.seconds);
  write(f.file.replace('.mp4', '.vtt'), `WEBVTT\n\n${f.chapters.map((c, i) => `${i + 1}\n${clock(c.at / films.fps)} --> ${clock(end(i))}\n${c.word}\n${c.text}\n`).join('\n')}`);
  write(`speech/${id}.md`, `# ${f.title}\n\nSpoken text for later. The film has no voice yet.\n\n${f.chapters.map((c, i) => `## ${clock(c.at / films.fps).slice(3, 8)} to ${clock(end(i)).slice(3, 8)} ${c.word}\n\n${c.speech}\n`).join('\n')}`);
}

const map = modules.list.map((m, i) => {
  const dir = `modules/${m.id}`;
  for (const s of m.slides) {
    write(`${dir}/slides/${s.id}.html`, slides[s.kind](s));
    write(`${dir}/slides/${s.id}.md`, `# ${s.kind === 'film' ? films[s.film].head : s.title}\n\n${s.speech}\n`);
  }
  write(`${dir}/quiz.json`, JSON.stringify(m.quiz.map((q) => ({ kind: 'Final', ...q })), null, 2) + '\n');
  write(`${dir}/README.md`, `${m.page.join('\n\n')}\n`);
  return { number: i + 1, id: m.id, title: m.title, knowledge: `${dir}/README.md`, topics: m.topics,
    slides: m.slides.map((s) => (s.sources ? { file: `${dir}/slides/${s.id}.html`, sources: s.sources } : `${dir}/slides/${s.id}.html`)),
    narration: m.slides.map((s) => `${dir}/slides/${s.id}.md`),
    ...(m.instructions ? { instructions: m.instructions.map((id) => ({ title: films[id].title, video: films[id].file, index: films[id].file.replace('.mp4', '.vtt') })) } : {}),
    quiz: `${dir}/quiz.json` };
});
const span = ([a, b]) => { const n = (m) => MONTHS[Math.floor(((m % 12) + 12) % 12)].slice(0, 3); return `${n(a)} to ${n(b - 0.01)}`; };
const host = (u) => new URL(u).hostname.replace('www.', '');
const table = ['| Pflanze | Botanisch | Zu sehen | Höhe | Hinweis | Bei Jekyll | Quellen |', '|---|---|---|---|---|---|---|', ...plants.map((p) => `| ${p.name} | ${p.latin} | ${span(p.seen)} | ${p.height} | ${p.note || '(keiner)'} | ${p.jekyll ? 'ja' : 'nein'} | ${p.sources.map((u) => `[${host(u)}](${u})`).join(', ')} |`)].join('\n');
write('FAKTEN.md', readFileSync(join(repo, 'FAKTEN.md'), 'utf8').replace(/<!-- plants -->[\s\S]*<!-- \/plants -->/, () => `<!-- plants -->\n${table}\n<!-- /plants -->`));
write('class-builder-mapping.json', JSON.stringify({ schema: 'class-builder-mapping/1', type: 'gardening', slug: 'one-border-four-seasons', course: modules.course, modules: map }, null, 2) + '\n');
console.log(`${map.length} modules, ${modules.list.reduce((n, m) => n + m.slides.length, 0)} slides, ${modules.list.reduce((n, m) => n + m.quiz.length, 0)} questions`);
