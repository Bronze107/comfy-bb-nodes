# Normalize Text — Design

## Problem

Prompt text pasted from chat apps, docs, or the web mixes fullwidth (Chinese) and
halfwidth (ASCII) punctuation, plus runs of stray spaces. Core ComfyUI has
`RegexReplace`/`StringReplace`/`TrimText` but no way to unify punctuation style,
and `Trim Text` only touches the ends of the string. Cleaning a prompt today
means chaining a dozen nodes.

## Goal

One node that takes prompt text and returns it with a single punctuation style
and tidy whitespace.

## Node

`NormalizeText` (category `text`) — added to the existing `text_nodes.py`, since
that module already owns text nodes and the test file pattern is established.

| Input | Type | Default | Meaning |
|---|---|---|---|
| `text` | String, multiline, dynamic_prompts | — | prompt to clean |
| `punctuation` | Combo | `to English` | `to English` / `to Chinese` / `keep` |
| `collapse_spaces` | Boolean | `True` | runs of whitespace → one space |
| `strip` | Boolean | `True` | trim leading/trailing whitespace |

Output: one String.

## Punctuation rules

Both punctuation modes start with `unicodedata.normalize("NFKC", text)`. NFKC
folds the fullwidth ASCII block (`，：？！（）　～`, `Ａ`→`A`, `１`→`1`, …) and
the CJK vertical/small presentation forms (`﹤`→`<`, `﹁`→`「`, …) into canonical
characters, so the tables below only need the CJK marks NFKC leaves alone.

### `to English`

1. Collapse runs of two or more dots to `...`. NFKC decomposes `…` into three
   dots already, so `……` arrives here as `......`.
2. Translate the CJK leftovers to ASCII: `。`→`.` `、`→`,` `「」『』`→`"`
   `【】〔〕`→`[]` `《》〈〉`→`<>` `“”`→`"` `‘’`→`'` `—` `–`→`-`.

No ambiguity — every CJK mark has one ASCII counterpart, so this direction is
unconditional.

### `to Chinese`

The ASCII direction is lossy and `.` is overloaded (decimals, filenames,
abbreviations), so a few marks are rule-guarded instead of mapped blindly:

1. Runs of two or more dots become `……` (before the period rule).
2. `"` alternates `“` / `”` by position. `'` is left alone — it is mostly an
   apostrophe (`don't`) and pairing it does more harm than good.
3. Translate `,` `!` `?` `:` `;` `(` `)` `[` `]` `~` to `，！？：；（）【】～`.
   `<`, `>`, `-` are not translated — `<tag>` and `well-known` should survive.
4. `,` between digits is left alone: `1,000` stays `1,000`.
5. `.` becomes `。` only when it follows a non-ASCII character and is not
   followed by an ASCII letter or digit.

   `你好. 世界` → `你好。 世界` · `你好.世界` → `你好。世界` · `你好."` → `你好。”`
   `3.14` · `file.txt` · `Dr. Smith` · `好.txt` → untouched.

   The failure mode of this rule is "left as ASCII", never "mangled".

### `keep`

Punctuation is left completely alone — no NFKC either, since NFKC would fold
`，` into `,`. Useful when the only job is whitespace cleanup.

## Whitespace

`collapse_spaces` runs `re.sub(r"\s+", " ", text)`. Python's Unicode `\s` already
covers the ideographic space U+3000. This flattens newlines too, which is what a
single-paragraph prompt wants; turn it off to keep line structure. `strip` trims
the ends.

## Out of scope

- Converting ASCII letters/digits to fullwidth (`A`→`Ａ`) — that is typography,
  not punctuation, and hurts tokenization.
- Preserving or pairing quotes across multiple node calls.
- Any node-level file or network access.
