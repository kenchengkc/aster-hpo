# Project website

The [Aster website](https://aster-hpo.vercel.app/) serves static HTML, CSS,
JavaScript and saved results from [website/](../website/). It runs no
experiments. Preview it from the repository root.

```bash
python3 -m http.server 4173 --bind 127.0.0.1 --directory website
```

Open [localhost](http://127.0.0.1:4173) and stop the server with Ctrl+C.

## Pages

| Path | Contents |
| --- | --- |
| `/` | Race figure, stopping rule, CPU and GPU chart, example |
| `/studies/` | One finding per study |
| `/studies/model-selection/` | Five selection methods, with interactive controls |
| `/studies/cpu/` | Racing against a full budget, pruning failures, C++ training |
| `/studies/cuda/` | A100 comparison and kernel counts |
| `/architecture/` | Runtime, features, limits and planned work |

The study sections used to sit on the home page. A short script in
`index.html` forwards old links such as `/#evidence` to the new pages.
Keep that map and every file under `/evidence/`, because other sites link
to them.

## Figures and numbers

[render_website_evidence.py](../scripts/render_website_evidence.py) draws the
race figure, the CPU and GPU chart and the default model selection table from
the saved records. It rewrites the regions between `<!-- render:NAME -->`
comments, so edit the script instead of the generated HTML.

```bash
python scripts/render_website_evidence.py
python -m pytest tests/test_website.py -q
```

The [tests](../tests/test_website.py) fail when a figure is out of date, a
headline number or table differs from its evidence file, an internal link or
old anchor breaks, or the example differs from the README. They also rerun the
search in the race figure with the current library.

The race figure uses the [noisy quadratic example](../examples/noisy_quadratic.py)
saved on September 16, 2026. Its [manifest](../website/evidence/smoke/manifest.json)
records the revision, seed and hashes. To compare a new run, write it to another
directory.

```bash
python examples/noisy_quadratic.py --workers 2 --configs 16 --seed 17 --output results/smoke
```

## Vercel configuration

The `aster-hpo` project publishes `main`. Set the root directory to
`website`, the framework preset to Other and the output directory to
`.`. Leave the build and install commands empty. Publishing the repository
root would expose unrelated files and could trigger Python application
detection. See [vercel.json](../website/vercel.json).

IBM Plex Sans and Mono are served from `website/assets/fonts` under the
[SIL Open Font License](../website/assets/fonts/OFL.txt).

## Check before publishing

- Run `node --check website/assets/site.js` and the tests above.
- Look at 1440, 768, 390 and 320 px widths. Use the search switch, the model
  selection controls and the copy button with a keyboard. Turn JavaScript off
  and check that the figures and tables remain.
- After deployment, open the home page, `/#evidence` and an evidence file.
