import re


_whitespace_re = re.compile(r"\s+")
_non_word_re = re.compile(r"[^a-zA-Z0-9%\-\s]")


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.strip().lower()
    text = _non_word_re.sub(" ", text)
    text = _whitespace_re.sub(" ", text)
    return text
