# One Border, Four Seasons

A class for the Class Builder: one garden border through a whole year. The class is described by `class-builder-mapping.json`.

| Where | What |
|---|---|
| `data/` | Plants, films, modules and quizzes: edit here |
| `tools/build.mjs` | Writes slides, transcripts, film indexes, quizzes and the mapping from `data/` |
| `shared/` | The year film, the walk film, the style and the script of all slides |
| `tools/blender/` | The border itself, built in Blender without any downloaded models |
| `speech/` | Spoken text for the films, in case a voice is added |
| `FAKTEN.md`, `DREHBUCH.md` | Sources and script (German) |

```bash
node tools/build.mjs
tools/render.sh /path/for/pictures
tools/films.sh /path/for/pictures
python3 tools/cover.py /path/for/pictures/year assets/cover.jpg
```

Rendering takes a few hours. `render.sh` runs one Blender at a time and keeps finished pictures.

## Good to know

- Learners never see the module `README.md` in the Class Builder, only the text of each slide. Safety notes belong into `speech` in `data/modules.json`.
- `shared/border.css` and `shared/year.js` serve all slides. After a change look at desktop, phone and the print view (no script).
- Words on a film sit away from the action: `"words": "up"` in `data/modules.json` moves them to the top right.
- Before a long render, make a few coarse pictures over the whole film and look at them.
