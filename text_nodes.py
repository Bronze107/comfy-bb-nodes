import os
import random
import re
import unicodedata

from comfy_api.latest import io
from folder_paths import (
    base_path,
    exists_annotated_filepath,
    get_annotated_filepath,
)


def resolve_path(path):
    if os.path.isabs(path):
        return path
    if exists_annotated_filepath(path):
        return get_annotated_filepath(path)
    return get_annotated_filepath(path, base_path)


def load_wildcard_lines(path):
    with open(path, encoding="utf-8-sig") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    if not lines:
        raise ValueError(f"No valid entries in wildcard file: {path}")
    return lines


def pick_random_line(lines, seed):
    if not lines:
        raise ValueError("Cannot pick from an empty list")
    return random.Random(seed).choice(lines)


def wildcard_replace(text, file_paths, seed):
    rng = random.Random(seed)
    lines = [load_wildcard_lines(resolve_path(p)) for p in file_paths]

    def pick(match):
        idx = int(match.group(1))
        if idx < 1 or idx > len(lines):
            raise ValueError(
                f"Placeholder __{idx}__ has no matching file (only {len(lines)} file(s))"
            )
        return rng.choice(lines[idx - 1])

    return re.sub(r"__(\d+)__", pick, text)


# CJK punctuation that NFKC leaves alone. The fullwidth ASCII marks (，：？！（）　)
# and the vertical/small presentation forms are already folded by NFKC by the time
# these tables are applied.
_CJK_PUNCT_TO_ASCII = str.maketrans({
    "。": ".", "、": ",",
    "「": '"', "」": '"', "『": '"', "』": '"',
    "【": "[", "】": "]", "〔": "[", "〕": "]",
    "《": "<", "》": ">", "〈": "<", "〉": ">",
    "“": '"', "”": '"', "‘": "'", "’": "'",
    "—": "-", "–": "-",
})

_ASCII_PUNCT_TO_CJK = str.maketrans({
    "!": "！", "?": "？", ":": "：", ";": "；",
    "(": "（", ")": "）", "[": "【", "]": "】", "~": "～",
})


def pair_double_quotes(text):
    out = []
    opening = True
    for ch in text:
        if ch == '"':
            out.append("“" if opening else "”")
            opening = not opening
        else:
            out.append(ch)
    return "".join(out)


def normalize_punctuation(text, mode):
    if mode == "keep":
        return text
    text = unicodedata.normalize("NFKC", text)
    if mode == "to English":
        # NFKC already turns U+2026 into three dots, which leaves dot runs of
        # every length; collapse them to a single ASCII ellipsis.
        return re.sub(r"\.{2,}", "...", text).translate(_CJK_PUNCT_TO_ASCII)
    text = re.sub(r"\.{2,}", "……", text)
    text = pair_double_quotes(text).translate(_ASCII_PUNCT_TO_CJK)
    text = re.sub(r"(?<!\d),(?!\d)", "，", text)
    # Only a period that ends a run of non-ASCII text is a sentence end; the
    # rest are decimals, filenames and abbreviations and must survive.
    return re.sub(r"(?<=[^\x00-\x7f])\.(?![0-9A-Za-z])", "。", text)


def normalize_text(text, punctuation, collapse_spaces, strip):
    text = normalize_punctuation(text, punctuation)
    if collapse_spaces:
        text = re.sub(r"\s+", " ", text)
    return text.strip() if strip else text


class LoadWildcardFile(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LoadWildcardFile",
            display_name="Load Wildcard File",
            category="text",
            description="Read a text file into a list of lines, skipping blank lines and # comments.",
            inputs=[
                io.String.Input("file_path", tooltip="Path to the wildcard text file."),
            ],
            outputs=[
                io.String.Output(
                    display_name="lines",
                    is_output_list=True,
                    tooltip="List of lines from the file.",
                ),
            ],
        )

    @classmethod
    def execute(cls, file_path):
        return io.NodeOutput(load_wildcard_lines(resolve_path(file_path)))


class RandomFromList(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RandomFromList",
            display_name="Random From List",
            category="text",
            description="Pick a random entry from a list, seeded for reproducibility.",
            is_input_list=True,
            inputs=[
                io.String.Input("strings", tooltip="List of strings to pick from.", force_input=True),
                io.Int.Input(
                    "seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, tooltip="Random seed."
                ),
            ],
            outputs=[
                io.String.Output(tooltip="Randomly picked string."),
            ],
        )

    @classmethod
    def execute(cls, strings, seed):
        return io.NodeOutput(pick_random_line(strings, seed[0]))


class WildcardReplace(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        file_template = io.Autogrow.TemplatePrefix(
            io.String.Input("file_path"),
            prefix="file_path",
            min=0,
        )
        return io.Schema(
            node_id="WildcardReplace",
            display_name="Wildcard Replace",
            category="text",
            description="Replace __1__, __2__, ... placeholders in the template with random lines from the corresponding files.",
            inputs=[
                io.String.Input("text", multiline=True, dynamic_prompts=True),
                io.Autogrow.Input("file_paths", template=file_template),
                io.Int.Input(
                    "seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, tooltip="Random seed."
                ),
            ],
            outputs=[
                io.String.Output(),
            ],
        )

    @classmethod
    def execute(cls, text, file_paths, seed):
        return io.NodeOutput(wildcard_replace(text, list(file_paths.values()), seed))


class NormalizeText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="NormalizeText",
            display_name="Normalize Text",
            category="text",
            description="Clean up prompt text: unify Chinese and English punctuation, collapse stray whitespace.",
            inputs=[
                io.String.Input("text", multiline=True, dynamic_prompts=True),
                io.Combo.Input(
                    "punctuation",
                    options=["to English", "to Chinese", "keep"],
                    default="to English",
                    tooltip=(
                        "to English folds every CJK and fullwidth punctuation mark to ASCII. "
                        "to Chinese applies Chinese punctuation to ASCII marks, but leaves a '.' alone "
                        "unless it follows a non-ASCII character, so '3.14' and 'Dr. Smith' survive. "
                        "keep only runs Unicode NFKC normalization."
                    ),
                ),
                io.Boolean.Input(
                    "collapse_spaces",
                    default=True,
                    tooltip="Collapse runs of whitespace, including newlines, into single spaces.",
                ),
                io.Boolean.Input(
                    "strip",
                    default=True,
                    tooltip="Trim leading and trailing whitespace.",
                ),
            ],
            outputs=[
                io.String.Output(),
            ],
        )

    @classmethod
    def execute(cls, text, punctuation, collapse_spaces, strip):
        return io.NodeOutput(normalize_text(text, punctuation, collapse_spaces, strip))
