# Storefront

A React/Vite single-page store used as the local test target of the Phase 3
checkout trials. It runs only on your own machine; nothing is sold and no
payment is processed.

```sh
npm ci
npm run dev        # serves on port 3000
```

The store reads `src/data/site.json`. That file is generated and ignored by
Git. The experiment harness writes it from `src/data/site_<mode>.json` plus
the withheld content before each run. In a fresh clone `npm run dev` creates
it from the redacted `site_emoji.json`, so product names and descriptions show
as `<REDACTED:...>` placeholders. See `REDACTIONS.md` at the repository root.

The product photos in `public/images/` are third-party images; they are not
covered by this repository's licence.

Node version: see `.nvmrc`.
