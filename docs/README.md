# The Geometry of Alignment — v2.0

Interactive research companion for *Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning*, accepted to the AAAI-27 AI Alignment Track.

Paper authors: Subramanyam Sahoo, Aman Chadha, Divya Chaudhary, Vinija Jain. The original article and citation remain at the same address. The new notebook notes are clearly marked editorial drafts for author approval and are not attributed to all four authors automatically.

## Deploy in the same GitHub Pages directory

1. Extract this ZIP. Copy the files **inside** the extracted archive into the directory currently served by GitHub Pages (usually `docs/` in `Direction-Not-Distance`). Replace matching website files; do not delete any research code, datasets, figures, or manuscript outside that directory.
2. Keep the `versions/v1/` subdirectory, `.nojekyll`, and all HTML/JS/CSS files. Commit and push. If Pages was already set to `main` / `docs`, no setting change is needed.
3. Confirm the live site at https://subramanyamsahoo.github.io/Direction-Not-Distance/ and the notebook at `/Direction-Not-Distance/notebook.html`.
4. The existing paper link and website BibTeX remain valid; the site is not deployed by this ZIP itself.

## Local use

Open `index.html` in a browser or run `python -m http.server 8000` from this folder and visit http://localhost:8000. No dependencies, API keys or model weights are needed. Browser clipboard access may require HTTPS or localhost; a manual-copy fallback is provided.

## Contents

- `index.html`: original research essay, original five labs, six new labs, claim ledger.
- `app.js`: original interactive mathematics.
- `research-labs.js`: six new mathematical laboratories and URL state sharing.
- `site.js`, `style.css`: navigation, notebook search and filters, stored reading theme, responsive styling.
- `notebook.html`: searchable research archive and research genealogy.
- `preserving-versus-optimizing.html`, `first-order-futures.html`, `coordinates-and-identity.html`, `the-granularity-of-oversight.html`: four substantial editorial draft notes, separate URLs.
- `feed.xml`, `atom.xml`: subscription feeds (update on publication of future notes).
- `changelog.html`, `versions/v1/`: version history and original site snapshot.
- `citation.bib`: original four-author website citation.
- `test.js`, `test-frontier.js`: pure numerical tests (`node test.js && node test-frontier.js`).

## Publishing future notes

Copy a note HTML file as a new stable slug, update title and description, text, approved authorship, date, status, references, and notebook card. Add the published article to RSS and Atom and update the changelog. Do not assign paper authors to subsequent articles without approval. Dates in draft notes denote preparation of this release, not peer-reviewed publication dates.

## Scientific scope

All interactive quantities are synthetic, computed in the browser. They are not live Qwen inference, new experiments, measured results, or empirical charts. The original paper's findings are described in words and in the evidence ledger. The new comparator constructions, gauge example, and counterexamples show possibilities, not experimental frequencies. The site uses the accepted paper's existing OpenReview link. It does not invent an arXiv identifier or DOI.

## Verification

Original and frontier numerical test suites each run 500 deterministic cases. Browser interaction checks exercised the six new labs, four failure presets, fork/rewind, share-link construction, theme toggle, notebook filtering, and mobile width using locally injected HTML/CSS/JS. The environment blocks normal file/HTTP navigation, so production hosting and end-to-end shared-URL navigation should be checked after deployment.
