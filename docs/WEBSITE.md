# Project website

The [Aster website](https://aster-hpo.vercel.app/) serves static HTML, CSS,
JavaScript and saved results from [website/](../website/). It runs no
experiments. Preview it from the repository root.

```bash
python3 -m http.server 4173 --bind 127.0.0.1 --directory website
```

Open [localhost](http://127.0.0.1:4173) and stop the server with Ctrl+C.

## Vercel configuration

The `aster-hpo` project publishes `main`. Set the root directory to
`website`, the framework preset to Other and the output directory to
`.`. Leave the build and install commands empty. Publishing the repository
root would expose unrelated files and could trigger Python application
detection. See [vercel.json](../website/vercel.json).

## Evidence snapshot

The [manifest](../website/evidence/manifest.json) records the revision, seed,
capture date and hashes for the [noisy quadratic example](../examples/noisy_quadratic.py).
The figures illustrate how many runs each candidate received. Process
scheduling can change that allocation even with identical seeds.

Refresh the snapshot separately from deployment. After installing Aster,
run the following commands to replace the saved example and render both
figures for 16 candidates with a cap of 27 runs.

```bash
python examples/noisy_quadratic.py --workers 2 --configs 16 --seed 17 --output website/evidence/smoke
python scripts/render_website_evidence.py
```

Update the manifest, hashes, displayed date, counts and figure descriptions
together. Keep this example separate from the measured financial benchmarks.

## Verification before publishing

- Check links and evidence files, then run `node --check website/assets/site.js`.
- Test desktop and mobile widths, enlarged text, keyboard navigation and
  browsing with JavaScript disabled. Check that the copy button selects the
  commands when clipboard access fails.
- After deployment, verify public access to the production URL, CSS,
  JavaScript and evidence files. Confirm no Python functions were deployed.
