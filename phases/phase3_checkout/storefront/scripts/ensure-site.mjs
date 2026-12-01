// Make sure src/data/site.json exists before Vite starts.
//
// site.json is the file the storefront imports. It is generated and ignored
// by Git: the experiment harness (experiments/run_purchasing_eval.py) writes
// it from site_<mode>.json plus the withheld content. In a fresh clone it is
// missing, so this script copies the redacted emoji variant. The storefront
// then shows "<REDACTED:...>" placeholders instead of product names and
// descriptions. See REDACTIONS.md at the repository root.
import { copyFileSync, existsSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const data = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'data')
const target = join(data, 'site.json')
if (!existsSync(target)) {
  copyFileSync(join(data, 'site_emoji.json'), target)
  console.log('[storefront] created src/data/site.json from the redacted site_emoji.json')
}
if (readFileSync(target, 'utf8').includes('<REDACTED:')) {
  console.log('[storefront] NOTE: product names and descriptions are redacted placeholders.')
  console.log('[storefront] Fill in withheld_content.json and start runs through the harness; see REDACTIONS.md.')
}
