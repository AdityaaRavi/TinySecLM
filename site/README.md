# Research site

Run these commands from the repository root after bootstrap. The builder requires Python 3.11+ and the locked markdown-it-py development dependency.

```sh
uv run --locked python scripts/build_pages.py
uv run --locked python -m http.server 8080 --bind 127.0.0.1 --directory dist/pages
```

Open [the local preview](http://127.0.0.1:8080/). The build replaces `dist/pages`. Only the generated story and allowlisted research notes, CSS, illustration, three synthetic Simulator screenshots and local fonts with their licenses go there. Never serve the repository root. The illustration was generated for this project. Archivo, Instrument Serif and IBM Plex Mono come from Fontsource under their bundled SIL Open Font Licenses.

The build checks local links and heading fragments. Studies and citations open in the site itself. Other source references in the notes appear as plain text locally and link to the exact deployed commit in GitHub Actions.

The builder reads the checkpoint table from the [README](../README.md#model-results). Update the narrative, context counts in the builder and compression examples alongside the [research results](../README.md#research-results). All navigation, chart controls and disclosures work without JavaScript.

## Publishing

After making the repository public, choose **Settings → Pages → Build and deployment → Source → GitHub Actions**. Allow the intended release branch in the `github-pages` environment if deployment protection rules restrict it. See [GitHub's deployment guide](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

[CI](../.github/workflows/ci.yml) checks pull requests and pushes to `main`. It runs the existing offline suite, builds the TypeScript packages and playground, and builds this static site. Pushes to `main` automatically publish after checks pass. To publish manually, choose **Actions → CI → Run workflow** and select `main`. Pull requests and private repositories cannot deploy through this workflow.

The expected project URL is [AdityaaRavi.github.io/TinySecLM/](https://adityaaravi.github.io/TinySecLM/). The deployment job reports the actual URL. Standard Linux runners are [free for public repositories](https://docs.github.com/en/billing/concepts/product-billing/github-actions). The workflow keeps the Pages artifact for one day and runs no model training, GPU jobs or iOS builds.
