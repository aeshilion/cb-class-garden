# One Border, Four Seasons

A class for the Class Builder: one garden border through a whole year. The class is described by `class-builder-mapping.json`.

| Where | What |
|---|---|
| `data/` | Plants, films, modules and quizzes: edit here |
| `tools/build.mjs` | Writes slides, transcripts, film indexes, quizzes and the mapping from `data/` |
| `shared/` | The films you drag (year, walk, iris, bud, planting depth), the style and the script of all slides |
| `tools/blender/` | The border and the gardener, built in Blender |
| `tools/human/` | The gardener's head: `head.py` shapes it from the MakeHuman base mesh |
| `speech/` | Spoken text for the films, in case a voice is added |
| `FAKTEN.md`, `DREHBUCH.md` | Sources and script (German) |

```bash
node tools/build.mjs
tools/render.sh /path/for/pictures
tools/films.sh /path/for/pictures
tools/blender/run.sh scene.py --out /path/for/pictures/card --months 0.58,3.75,7.75,9.17 --size 1600x1200
python3 tools/cover.py /path/for/pictures/card assets/card.webp 1600 1200 0.25 0.5 0.75
tools/blender/run.sh scene.py --out /path/for/pictures/banner --months 0.58,3.75,7.75,9.17 --size 1920x1080 --eye 1.75,-8.6,2.55 --target 0.03,0.05,0.21 --lens 36
python3 tools/cover.py /path/for/pictures/banner assets/banner.webp 1920 1080 0.366 0.5 0.642
```

Rendering takes a few hours. `render.sh` runs one Blender at a time and keeps finished pictures.

## Good to know

- Learners never see the module `README.md` in the Class Builder, only the text of each slide. Safety notes belong into `speech` in `data/modules.json`.
- `shared/border.css` and `shared/year.js` serve all slides. After a change look at desktop, phone and the print view (no script).
- Words on a film sit away from the action: `"words": "up"` in `data/modules.json` moves them to the top right, `"up slim"` keeps them in two lines there.
- The iris slides stop at picture numbers (`turn`, `open`, `shut`, `stops`, `end`, `last`) in `data/modules.json`, 24 pictures per second. New pictures, new numbers.
- Before a long render, make a few coarse pictures over the whole film and look at them.

## Credits

The gardener is invented and shows no real person. His head uses the MakeHuman base mesh and shape files and the skin "Middleage Slavic Male" by jartur69 from the MakeHuman community, all CC0 (public domain). Everything else was built for this class.

The gardener in the planting film is invented too. Its pictures were made with AI from the 3D model of this class.
