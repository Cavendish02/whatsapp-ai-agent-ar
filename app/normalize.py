"""Arabic text normalization used by retrieval and intent rules."""
import re

_DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰ]")
_TATWEEL = "ـ"
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize(text: str) -> str:
    t = text.strip().lower().translate(_ARABIC_DIGITS)
    t = _DIACRITICS.sub("", t).replace(_TATWEEL, "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[^\w\s#]", " ", t)  # drop punctuation, keep '#' for order numbers
    t = re.sub(r"([^\d\s])\1{2,}", r"\1", t)  # "هلااااا" -> "هلا" (digits untouched: 99999 stays)
    return re.sub(r"\s+", " ", t).strip()
