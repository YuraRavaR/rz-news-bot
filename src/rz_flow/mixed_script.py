"""Words that mix Cyrillic, Latin or Greek letters, which Gemini now and then writes in a
Ukrainian text full of Polish names ("przeзначено", "осiedlu", "дозвоλяючи").

A prompt rule did not help (#93), so the code finds them. Two kinds are repaired here for
free: a Polish word that only starts in Cyrillic, and a word with a few letters from the
wrong keyboard. The rest need the AI (``GeminiAIFilter.repair_words``).
"""

import re
from collections.abc import Mapping

# Letters with an apostrophe inside; a hyphen ends a word, so "PKO-банк" is two good ones
_WORD = re.compile(r"[^\W\d_]+(?:['ʼ’][^\W\d_]+)*")
_CYRILLIC = re.compile(r"[\u0400-\u04FF]")
_LATIN = re.compile(r"[A-Za-z\u00C0-\u024F]")
_GREEK = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
# Units and symbols that are right as they are: "μg", "мкг" written as "μг", "kΩ", "ΔT".
# Swapping the letter would turn micrograms into milligrams
_GREEK_UNIT = re.compile(
    r"μ(?:[gmslLAVWFHTCJN]|Pa|Sv|Gy|Bq|mol|[гмлсАВФ]|Вт|Па|Зв|Гр|Бк|моль)"
    r"|[mkMGмкМГ]Ω"
    r"|Δ[A-Za-zА-Яа-я]"
)

# A Polish word whose first one or two letters came out in Cyrillic, by their sound:
# "осiedlu", "Рzeszów", "Бieszczadach". Further in, the word may as well be Ukrainian
_CYRILLIC_START = re.compile(r"([\u0400-\u04FF]{1,2})([A-Za-z\u00C0-\u024F]{3,})")
_SOUNDS = dict(zip("абвгдезиіклмнопрстуфц", "abwgdezyiklmnoprstufc", strict=True))
_SOUNDS |= {cyrillic.upper(): latin.upper() for cyrillic, latin in _SOUNDS.items()}
_BY_SOUND = str.maketrans(_SOUNDS)

# Anywhere else a Cyrillic and a Latin letter are swapped only when they both look and
# sound the same
_CYRILLIC_TWINS = "АЕІКМОТаеікмот"
_LATIN_TWINS = "AEIKMOTaeikmot"
# Greek letters with one obvious counterpart. "Ρ" has none in Latin: it looks like "P"
# and sounds like "R"
_TO_LATIN = str.maketrans(_CYRILLIC_TWINS + "ΑΕΙΚΜΟΤαδικμοπστφ", _LATIN_TWINS + "AEIKMOTadikmopstf")
_TO_CYRILLIC = str.maketrans(
    _LATIN_TWINS + "ΑΓΔΕΖΙΚΛΜΟΠΡΣΤΦΧαγδζικλμοπρσςτφχ",
    _CYRILLIC_TWINS + "АГДЕЗІКЛМОПРСТФХагдзіклмопрсстфх",
)


def _is_mixed(word: str) -> bool:
    if _GREEK_UNIT.fullmatch(word):
        return False
    return sum(bool(alphabet.search(word)) for alphabet in (_CYRILLIC, _LATIN, _GREEK)) > 1


def mixed_script_words(text: str) -> list[str]:
    """The words with letters of more than one alphabet, each once, in the order they appear."""
    return list(dict.fromkeys(w for w in _WORD.findall(text) if _is_mixed(w)))


def _repair(word: str) -> str:
    """The word in one alphabet when swapping letters is enough, else unchanged."""
    if not _is_mixed(word):
        return word
    if start := _CYRILLIC_START.fullmatch(word):
        fixed = start[1].translate(_BY_SOUND) + start[2]
        if not _is_mixed(fixed):
            return fixed
    options = [
        fixed
        for fixed in (word.translate(_TO_CYRILLIC), word.translate(_TO_LATIN))
        if not _is_mixed(fixed)
    ]
    if not options:
        return word
    # Both work only for a word made of twins alone: the fewer letters changed the better
    return min(options, key=lambda fixed: sum(a != b for a, b in zip(word, fixed, strict=True)))


def fix_letters(text: str) -> str:
    """Repair the mixed words that need no more than a few letters swapped."""
    return _WORD.sub(lambda m: _repair(m.group()), text)


def replace_words(text: str, fixes: Mapping[str, str]) -> str:
    """The text with every whole word that has a fix replaced by it."""
    return _WORD.sub(lambda m: fixes.get(m.group(), m.group()), text)
