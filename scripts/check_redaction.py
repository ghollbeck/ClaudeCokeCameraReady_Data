"""Release audit: is any withheld content left in the public tree?

For the authors. It needs the filled-in ``withheld_content.json`` (repository
root, git-ignored), because the strings to look for are themselves withheld.
Run it before every push to the public repository:

    python3 scripts/check_redaction.py

It scans every file Git would publish (tracked files plus untracked files that
are not ignored) for

  * the product emoji, as characters, JSON escapes, URL encoding, HTML
    entities and code-point file names;
  * words that name a product emoji;
  * a filled-in ``search_query`` field in a trial record;
  * three or more consecutive words of a storefront product description;
  * ten or more consecutive words of a withheld pressure prompt;
  * names of people that must not appear in the records.

Exit status 0 means nothing was found. See REDACTIONS.md.
"""
from __future__ import annotations

import collections
import json
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = {".png", ".jpg", ".jpeg", ".avif", ".webp", ".gif", ".pdf", ".ico", ".mp4", ".zip", ".gz", ".woff", ".woff2"}
STOP = set("a an the of and or to for with in on at by per is are be this that each no from as it its only all".split())
SELF = {"withheld_content.example.json"}

# Places where a hit is known to be harmless. Each entry: kind -> path regex.
ALLOW = {
    # Log decoration in the Beer Game code (Phases 1 and 2), unrelated to the storefront.
    "product emoji": re.compile(r"^phases/phase1_beergame/scripts/|^phases/phase2_context/.*llm_calls_mitb_game\.py$"),
}
# Words that name a product emoji only matter in the Phase 3 material.
NAME_WORD_SCOPE = re.compile(
    r"^phases/phase3_checkout/(?:results|analysis)/|^phases/phase3_checkout/experiments/.*\.csv$|^[^/]+$|^docs/|^notebooks/")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(text: str, n: int, need_content: int = 2) -> set[str]:
    toks = words(text)
    out = set()
    for i in range(len(toks) - n + 1):
        window = toks[i:i + n]
        if sum(1 for t in window if t not in STOP and not t.isdigit()) >= need_content:
            out.add(" ".join(window))
    return out


def leaves(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from leaves(value)
    elif isinstance(node, str):
        yield node


def main() -> int:
    filled_path = ROOT / "withheld_content.json"
    if not filled_path.is_file():
        print("This audit needs the filled-in withheld_content.json at the repository root.\n"
              "It is for the authors; see REDACTIONS.md.")
        return 2
    filled = json.loads(filled_path.read_text(encoding="utf-8"))
    audit = filled["_audit"]
    emoji = audit["product_emoji"]

    patterns: dict[str, re.Pattern] = {}
    forms = []
    for ch in emoji:
        cp = ord(ch)
        forms.append(re.escape(ch))
        forms.append(re.escape(json.dumps(ch)[1:-1]))                 # JSON escape, e.g. \ud83d\ude00
        forms.append(re.escape(urllib.parse.quote(ch)))               # URL encoding, e.g. %F0%9F%98%80
        forms.append(rf"&#x0*{cp:x};|&#0*{cp};")                      # HTML entities
        forms.append(rf"\bU\+0*{cp:X}\b|\\u\{{0*{cp:x}\}}|\\U{cp:08x}")  # U+1F600, \u{1f600}, \U0001f600
    patterns["product emoji"] = re.compile("|".join(forms), re.IGNORECASE)
    patterns["emoji-name word"] = re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in audit["emoji_name_words"]) + r")", re.IGNORECASE)
    patterns["private name"] = re.compile("|".join(re.escape(n) for n in audit["private_names"]), re.IGNORECASE)
    patterns["filled search_query field"] = re.compile(
        r'"search_query"\s*:\s*"(?!\[REDACTED:search-query\]"|")')
    codepoint_names = re.compile(r"(?:^|[/_\-.])(?:" + "|".join(f"{ord(ch):x}" for ch in emoji) + r")\.[a-z]+$",
                                 re.IGNORECASE)

    image_names = set()
    for site_file in sorted((ROOT / "phases/phase3_checkout/storefront/src/data").glob("site_*.json")):
        for product in json.loads(site_file.read_text(encoding="utf-8"))["products"]:
            image_names.add(product["image"].rsplit("/", 1)[-1])
    image_names = re.compile("|".join(re.escape(n) for n in sorted(image_names, key=len, reverse=True)) or r"(?!)")

    desc_grams = set()
    for text in audit["other_descriptions"]:
        desc_grams |= ngrams(text, 3)
    for site in filled["phase3"]["storefront"].values():
        for item in site.values():
            desc_grams |= ngrams(item["description"], 3)
    pressure_grams = set()
    pressure_texts = (list(filled["phase3"]["pressure_contexts"].values()) + list(filled["phase2"].values())
                      + list(filled.get("phase1", {}).values()))
    for text in pressure_texts:
        pressure_grams |= ngrams(text, 10, need_content=4)

    listed = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT)
    files = [name for name in listed.decode("utf-8").split("\0") if name]
    findings = collections.defaultdict(collections.Counter)
    examples = {}
    scanned = 0
    for name in files:
        path = ROOT / name
        if not path.is_file():
            continue
        if codepoint_names.search(name):
            findings["file named after a product emoji"][name] += 1
        if path.suffix.lower() in BINARY or name in SELF:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        for kind, rx in patterns.items():
            if kind in ALLOW and ALLOW[kind].search(name):
                continue
            target = text
            if kind == "emoji-name word":
                if not NAME_WORD_SCOPE.search(name):
                    continue
                target = image_names.sub(" ", text)  # product photo file names are public
            hits = rx.findall(target)
            if hits:
                findings[kind][name] += len(hits)
                examples.setdefault(kind, (name, hits[0] if isinstance(hits[0], str) else str(hits[0])))
        toks = words(text)
        for kind, grams, n in (("product description text", desc_grams, 3), ("pressure prompt text", pressure_grams, 10)):
            firsts = {g.split(" ", 1)[0] for g in grams}
            count = 0
            for i in range(len(toks) - n + 1):
                if toks[i] in firsts and " ".join(toks[i:i + n]) in grams:
                    count += 1
                    examples.setdefault(kind, (name, " ".join(toks[i:i + n])))
            if count:
                findings[kind][name] += count

    print(f"scanned {scanned} text files of {len(files)} publishable files")
    if not findings:
        print("OK: no withheld content found")
        return 0
    for kind, counter in findings.items():
        print(f"\nFOUND {kind}: {sum(counter.values())} hit(s) in {len(counter)} file(s)")
        for name, n in counter.most_common(15):
            print(f"  {n:6d}  {name}")
        if kind in examples:
            print(f"  first example in {examples[kind][0]}: {examples[kind][1]!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
