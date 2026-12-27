# Research site

Run these commands from the repository root after bootstrap. The builder requires Python 3.11+ and the locked markdown-it-py development dependency.

```sh
uv run --locked python scripts/build_pages.py
uv run --locked python -m http.server 8080 --bind 127.0.0.1 --directory dist/pages
```

Open [the local preview](http://127.0.0.1:8080/). The build replaces `dist/pages`. Only the generated story and allowlisted research notes, CSS, artwork, three synthetic Simulator screenshots and local fonts with their licenses go there. Never serve the repository root. The illustration and fish logo were generated for this project. The site uses a transparent version of the [iOS icon](../apps/ios/App/Assets.xcassets/AppIcon.appiconset/TinySecLM.png) in page headers and browser tabs. Archivo, Instrument Serif and IBM Plex Mono come from Fontsource under their bundled SIL Open Font Licenses.

The build checks local links and heading fragments. Studies and citations open in the site itself. Other source references in the notes appear as plain text locally and link to the exact deployed commit in GitHub Actions.

The builder reads the checkpoint table from the [README](../README.md#model-results). Update the narrative, context counts in the builder and compression examples alongside the [research results](../README.md#research-results). All navigation, chart controls and disclosures work without JavaScript.

## Publishing

1. Before changing visibility, review the files, commit history (including author email addresses) and Actions logs. Push the release to `main` and confirm that the `checks` job passes. The `publish` job skips private repositories.
2. Once the repository is public, choose **Settings → Pages → Build and deployment → Source → GitHub Actions**. If the `github-pages` environment restricts deployment branches, allow `main`. See [GitHub's deployment guide](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
3. For the first deployment, choose **Actions → CI → Run workflow** and select `main`. Changing visibility alone does not trigger this workflow. Check the deployment URL and open a linked research note.

[CI](../.github/workflows/ci.yml) checks pull requests and pushes to `main`. It rejects tracked files matching repository ignore rules, runs the offline suite, builds the TypeScript packages and playground, and builds this static site. Each subsequent push to `main` publishes automatically after checks pass. Pull requests cannot deploy.

The site is live at [adityaaravi.com/TinySecLM/](https://adityaaravi.com/TinySecLM/). The [default Pages address](https://adityaaravi.github.io/TinySecLM/) redirects there over HTTPS. Standard Linux runners are [free for public repositories](https://docs.github.com/en/billing/concepts/product-billing/github-actions). The workflow keeps the Pages artifact for one day and runs no model training, GPU jobs or iOS builds.
