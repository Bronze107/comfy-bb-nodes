import importlib.util
from pathlib import Path

import pytest

_IMPL = Path(__file__).resolve().parent.parent / "text_nodes.py"
_spec = importlib.util.spec_from_file_location("comfy_bb_text_nodes", _IMPL)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)

normalize_punctuation = _impl.normalize_punctuation
normalize_text = _impl.normalize_text
pair_double_quotes = _impl.pair_double_quotes


def to_english(text):
    return normalize_punctuation(text, "to English")


def to_chinese(text):
    return normalize_punctuation(text, "to Chinese")


class TestToEnglish:
    @pytest.mark.parametrize("src,expected", [
        ("你好。世界", "你好.世界"),
        ("红、绿、蓝", "红,绿,蓝"),
        ("真的吗？是的！", "真的吗?是的!"),
        ("注意：开始；结束", "注意:开始;结束"),
        ("（括号）", "(括号)"),
        ("【标题】", "[标题]"),
        ("〔序言〕", "[序言]"),
        ("《书名》", "<书名>"),
        ("〈章节〉", "<章节>"),
        ("「引用」", '"引用"'),
        ("『引用』", '"引用"'),
        ("“双引号”", '"双引号"'),
        ("‘单引号’", "'单引号'"),
        ("破折——号", "破折--号"),
        ("等等……", "等等..."),
        ("等等…", "等等..."),
        ("a......b", "a...b"),
    ])
    def test_cjk_punctuation_maps_to_ascii(self, src, expected):
        assert to_english(src) == expected

    @pytest.mark.parametrize("src,expected", [
        ("Ａ１", "A1"),
        ("，：？！", ",:?!"),
        ("　空格", " 空格"),
        ("﹁竖排﹂", '"竖排"'),
    ])
    def test_fullwidth_and_presentation_forms_fold_via_nfkc(self, src, expected):
        assert to_english(src) == expected

    def test_ascii_untouched(self):
        assert to_english("a well-known dog, v2.0 (fast)") == "a well-known dog, v2.0 (fast)"


class TestToChinese:
    @pytest.mark.parametrize("src,expected", [
        ("你好, 世界", "你好， 世界"),
        ("真的吗?", "真的吗？"),
        ("开始!", "开始！"),
        ("注意:", "注意："),
        ("a;b", "a；b"),
        ("(x)", "（x）"),
        ("[1] item", "【1】 item"),
        ("a~b", "a～b"),
    ])
    def test_ascii_punctuation_maps_to_cjk(self, src, expected):
        assert to_chinese(src) == expected

    @pytest.mark.parametrize("src,expected", [
        ("你好. 世界", "你好。 世界"),
        ("你好.世界", "你好。世界"),
        ("你好.", "你好。"),
    ])
    def test_period_after_non_ascii_becomes_full_stop(self, src, expected):
        assert to_chinese(src) == expected

    @pytest.mark.parametrize("src,expected", [
        ("3.14", "3.14"),
        ("file.txt", "file.txt"),
        ("Dr. Smith", "Dr. Smith"),
        ("好.txt", "好.txt"),
        ("v2.0", "v2.0"),
    ])
    def test_period_otherwise_untouched(self, src, expected):
        assert to_chinese(src) == expected

    def test_comma_between_digits_untouched(self):
        assert to_chinese("1,000 apples") == "1,000 apples"

    def test_ellipsis_becomes_chinese_ellipsis(self):
        assert to_chinese("等等...") == "等等……"

    def test_chinese_ellipsis_survives(self):
        assert to_chinese("等等……") == "等等……"

    @pytest.mark.parametrize("src,expected", [
        ('"hello"', "“hello”"),
        ('a"b"c', "a“b”c"),
        ('"a" and "b"', "“a” and “b”"),
        ('他说"你好."', "他说“你好。”"),
    ])
    def test_ascii_double_quotes_pair_up(self, src, expected):
        assert to_chinese(src) == expected

    def test_existing_chinese_quotes_untouched(self):
        assert to_chinese("“你好”") == "“你好”"

    def test_apostrophe_untouched(self):
        assert to_chinese("don't") == "don't"

    @pytest.mark.parametrize("src,expected", [
        ("<tag>", "<tag>"),
        ("well-known", "well-known"),
    ])
    def test_angle_brackets_and_hyphen_untouched(self, src, expected):
        assert to_chinese(src) == expected


class TestKeep:
    def test_punctuation_untouched(self):
        assert normalize_punctuation("你好，世界. Ａ１", "keep") == "你好，世界. Ａ１"

    def test_no_nfkc(self):
        assert normalize_punctuation("Ａ１", "keep") == "Ａ１"


class TestPairDoubleQuotes:
    def test_balanced(self):
        assert pair_double_quotes('"a" "b"') == "“a” “b”"

    def test_empty(self):
        assert pair_double_quotes("") == ""

    def test_no_quotes(self):
        assert pair_double_quotes("abc") == "abc"


class TestWhitespace:
    def test_collapse_and_strip(self):
        assert normalize_text("  a   b  ", "keep", True, True) == "a b"

    def test_collapse_flattens_newlines(self):
        assert normalize_text("a\n\nb", "keep", True, True) == "a b"

    def test_collapse_handles_ideographic_space(self):
        assert normalize_text("a　b", "keep", True, True) == "a b"

    def test_collapse_without_strip_keeps_ends(self):
        assert normalize_text("  a   b  ", "keep", True, False) == " a b "

    def test_strip_without_collapse_keeps_inner(self):
        assert normalize_text("  a   b  ", "keep", False, True) == "a   b"

    def test_both_off_is_identity(self):
        assert normalize_text("  a   b  ", "keep", False, False) == "  a   b  "


class TestNormalizeText:
    def test_full_pipeline(self):
        src = "  你好。 世界！  「引用」，Ａ１…  "
        assert normalize_text(src, "to English", True, True) == '你好. 世界! "引用",A1...'

    def test_to_chinese_pipeline(self):
        src = "  你好. 世界!  "
        assert normalize_text(src, "to Chinese", True, True) == "你好。 世界！"
