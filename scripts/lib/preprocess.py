import re
from functools import lru_cache


_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+", flags=re.UNICODE)


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=1)
def _stopwords_ru() -> set[str]:
    import nltk
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("russian"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        return set(stopwords.words("russian"))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text, flags=re.UNICODE)


def preprocess(text: str, strategy: str) -> str:
    if strategy == "raw":
        return text
    if strategy == "lowercase":
        return text.lower()
    if strategy == "normalize":
        t = text.lower()
        t = _PUNCT_RE.sub(" ", t)
        return _WS_RE.sub(" ", t).strip()
    if strategy == "no_stopwords":
        sw = _stopwords_ru()
        tokens = [tok for tok in _tokenize(text.lower()) if tok not in sw]
        return " ".join(tokens)
    if strategy == "lemmatize":
        m = _morph()
        sw = _stopwords_ru()
        out = []
        for tok in _tokenize(text.lower()):
            if tok in sw:
                continue
            out.append(m.parse(tok)[0].normal_form)
        return " ".join(out)
    raise ValueError(f"unknown preprocess strategy: {strategy}")


STRATEGIES = ["raw", "lowercase", "normalize", "no_stopwords", "lemmatize"]
