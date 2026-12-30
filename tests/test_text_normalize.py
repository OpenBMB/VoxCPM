from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType("voxcpm")
pkg.__path__ = [str(ROOT / "src" / "voxcpm")]
sys.modules.setdefault("voxcpm", pkg)

# text_normalize imports regex/inflect/wetext at module level. Stub them when
# they are not installed so these pure splitting tests can still run.
try:
    import regex  # noqa: F401
except ImportError:
    regex_stub = types.ModuleType("regex")
    regex_stub.UNICODE = 0
    regex_stub.compile = lambda *args, **kwargs: types.SimpleNamespace(sub=lambda repl, text: text)
    sys.modules["regex"] = regex_stub

try:
    import inflect  # noqa: F401
except ImportError:
    inflect_stub = types.ModuleType("inflect")
    inflect_stub.engine = object
    sys.modules["inflect"] = inflect_stub

try:
    import wetext  # noqa: F401
except ImportError:
    wetext_stub = types.ModuleType("wetext")
    wetext_stub.Normalizer = object
    sys.modules["wetext"] = wetext_stub

from voxcpm.utils.text_normalize import TextNormalizer, split_paragraph


def test_split_paragraph_keeps_trailing_text_without_punctuation():
    utts = split_paragraph(
        "First sentence here. Second part has no ending",
        tokenize=str.split,
        lang="en",
        token_max_n=5,
        token_min_n=2,
        merge_len=2,
    )

    assert utts == ["First sentence here.", " Second part has no ending"]


def test_split_paragraph_keeps_chinese_trailing_text():
    utts = split_paragraph(
        "第一句。第二句没有结尾",
        tokenize=str.split,
        lang="zh",
        token_max_n=6,
        token_min_n=3,
        merge_len=2,
    )

    assert utts == ["第一句。", "第二句没有结尾"]


def test_split_paragraph_quote_after_leading_punctuation():
    utts = split_paragraph('."Hello there." She left', tokenize=str.split, lang="en")

    assert "".join(utts) == '"Hello there." She left'


def test_normalize_split_returns_sentences_instead_of_none():
    normalizer = object.__new__(TextNormalizer)
    normalizer.tokenizer = None
    normalizer.en_tn_model = types.SimpleNamespace(normalize=lambda text: text)
    normalizer.inflect_parser = types.SimpleNamespace(number_to_words=lambda text: text)

    result = normalizer.normalize("Hello world. Bye now", split=True)

    assert result == ["Hello world. Bye now"]
    assert normalizer.normalize("Hello world.") == "Hello world."
