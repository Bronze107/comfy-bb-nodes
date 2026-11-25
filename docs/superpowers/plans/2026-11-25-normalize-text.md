# Normalize Text — Implementation Plan

Spec: `../specs/2026-11-25-normalize-text-design.md`

## Steps

1. **`text_nodes.py`** — add module-level helpers so tests can import them
   directly, matching `test_wildcards.py`:
   - `_CJK_PUNCT_TO_ASCII` / `_ASCII_PUNCT_TO_CJK` as `str.maketrans` tables.
   - `pair_double_quotes(text)` — alternate `"` into `“` / `”`.
   - `normalize_text(text, punctuation, collapse_spaces, strip)` — the pipeline
     from the spec, in this order: NFKC → punctuation → collapse → strip.
   - `NormalizeText(io.ComfyNode)` with the four inputs and one String output.

2. **`__init__.py`** — import `NormalizeText`, add it to `BBExtension.get_node_list`.

3. **`tests/test_normalize_text.py`** — importlib-load `text_nodes.py` like the
   other tests and cover:
   - `to English`: `。、？！：；（）【】《》「」“”‘’`, `——`, `……`/`…`, NFKC
     fullwidth letters/digits, ideographic space.
   - `to Chinese`: comma, digit-comma preserved, `.` after CJK (with and without
     trailing space/quote), `.` after ASCII preserved, `...` → `……`, quote
     pairing, brackets, `!?:;()[]~`.
   - `keep`: punctuation untouched.
   - whitespace: `collapse_spaces` and `strip` on/off, newline flattening.

4. **Run** `python_embeded/python.exe -m pytest custom_nodes/comfy-bb-nodes/tests -q`
   from the ComfyUI root.

## Not doing

- No changes to any core ComfyUI file.
- No new module — `text_nodes.py` is the owner for text nodes.
