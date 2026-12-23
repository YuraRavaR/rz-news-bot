"""Words mixing alphabets: found, and repaired when a few letters are enough.

The Cyrillic and Latin mixes and "дозвоλяючи" came from real Gemini answers.
"""

import pytest

from rz_flow.mixed_script import fix_letters, mixed_script_words, replace_words


def test_finds_each_mixed_word_once_in_order() -> None:
    text = "На ul. Krakowською przeзначено 15 млн, ще раз przeзначено."

    assert mixed_script_words(text) == ["Krakowською", "przeзначено"]


@pytest.mark.parametrize(
    "text",
    [
        "Філія Rzeszowskiego Domu Kultury на ul. Langiewicza",
        "PKO-банк, T-Mobile, 2D-фільм, 120 zł, зв'язок, м'яч",
        "PM10: 85 μg/m³, 85 μг/м³, 5 μm, 10 kΩ, β-каротин",  # Greek units and symbols
        "3 μmol, 3 μмоль, 20 μPa, 2 μГр, 5 mΩ, ΔT",
        "",
    ],
)
def test_words_in_one_alphabet_are_fine(text: str) -> None:
    assert mixed_script_words(text) == []
    assert fix_letters(text) == text


@pytest.mark.parametrize(
    ("broken", "fixed"),
    [
        ("осiedlu", "osiedlu"),  # "ос" by its sound, not "oc" by its look
        ("Рzeszów", "Rzeszów"),
        ("Бieszczadach", "Bieszczadach"),
        ("Мaska", "Maska"),
        ("Кrólowa", "Królowa"),
        ("зi", "зі"),  # Latin "i"
        ("кармбoль", "кармболь"),
        ("дозвоλяючи", "дозволяючи"),  # Greek "λ"
        ("Πослуги", "Послуги"),
        ("μи", "ми"),  # not a unit
        ("дозвоλяючi", "дозволяючі"),  # Greek "λ" and Latin "i"
        ("Rzeszοwa", "Rzeszowa"),  # Greek "ο"
    ],
)
def test_a_few_wrong_letters_are_repaired(broken: str, fixed: str) -> None:
    result = fix_letters(f"До {broken}, після.")

    assert result == f"До {fixed}, після."
    assert mixed_script_words(result) == []


def test_a_word_of_twins_alone_goes_to_the_alphabet_of_most_letters() -> None:
    assert fix_letters("Tак") == "Так"  # one Latin letter
    assert fix_letters("Тak") == "Tak"  # one Cyrillic letter


@pytest.mark.parametrize(
    "word",
    [
        "przeзначено",
        "Krakowською",
        "поżyчку",
        "Людomira",
        "Ринкu",
        "зустріψ",  # no obvious counterpart
        "Ρodkarpacia",  # Greek "Ρ" looks like "P" and sounds like "R"
    ],
)
def test_other_words_are_left_for_the_ai(word: str) -> None:
    assert fix_letters(word) == word
    assert mixed_script_words(word) == [word]


def test_replaces_whole_words_only() -> None:
    fixes = {"zапис": "запис"}

    assert replace_words("zапис, zаписи, (zапис)", fixes) == "запис, zаписи, (запис)"
