"""Deterministic gate for explicit speaking-voice evidence: no model calls.

All names and sentences are invented fixtures. The gate must keep a statement
only when the quote is literally in the text and the character is the
attributed participant of the quote's own context.
"""

from src.voice_evidence import (
    HIGH,
    KIND,
    LOW,
    attribution_problem,
    fold,
    merge,
    register_violations,
    registers,
    stated_register,
    verify_items,
)

TEXT = (
    "Corvin Ashby stepped into the ferry house. His voice was a gravelly bass that filled the room.\n"
    "Mira laughed at the door. Old Dunstan, the ferryman, had a thin, high-pitched voice.\n"
    "Mira turned. \u201cYou\u2019re late,\u201d she said in her clipped coastal accent.\n"
    "Corvin Ashby\u2019s voice was a gravelly bass, and Mira flinched."
)
PEOPLE = {"corvin_ashby": "Corvin Ashby", "mira": "Mira"}


# ##################################################################
# literal quote, sentence names only the character
def test_named_sentence_and_pronoun_continuation_attach() -> None:
    assert attribution_problem(TEXT, "His voice was a gravelly bass that filled the room.", "corvin_ashby", PEOPLE) is None
    assert attribution_problem(TEXT, "she said in her clipped coastal accent", "mira", PEOPLE) is None


# ##################################################################
# test c: a clue about X sitting next to Y never attaches to Y
def test_mistaken_attribution_is_dropped() -> None:
    # pronoun continuation resolves to Corvin, never to the other speaker
    assert attribution_problem(TEXT, "His voice was a gravelly bass that filled the room.", "mira", PEOPLE) == "pronoun_resolves_elsewhere"
    # a person the cast does not know (non-speaking) is still someone else
    assert attribution_problem(TEXT, "Old Dunstan, the ferryman, had a thin, high-pitched voice.", "mira", PEOPLE) == "names_another_character"
    # a sentence naming two people attaches only to the one the quote names
    assert attribution_problem(TEXT, "Ashby\u2019s voice was a gravelly bass", "corvin_ashby", PEOPLE) is None
    assert attribution_problem(TEXT, "Ashby\u2019s voice was a gravelly bass", "mira", PEOPLE) == "names_another_character"


# ##################################################################
# the quote must literally appear; only typography is folded
def test_quote_must_be_literal() -> None:
    assert attribution_problem(TEXT, "His voice was a deep gravelly bass.", "corvin_ashby", PEOPLE) == "quote_not_in_text"
    # curly vs straight apostrophes are the same text
    assert attribution_problem(TEXT, "\u201cYou're late,\u201d she said in her clipped coastal accent", "mira", PEOPLE) is None
    assert fold("a\u2019b  \n c") == "a'b c"


def test_non_voice_statement_is_dropped() -> None:
    assert attribution_problem(TEXT, "Corvin Ashby stepped into the ferry house.", "corvin_ashby", PEOPLE) == "not_a_voice_statement"


# ##################################################################
# a name word shared by two people identifies neither
def test_shared_name_word_identifies_nobody() -> None:
    people = {"ann_reed": "Ann Reed", "tom_reed": "Tom Reed"}
    text = "Reed spoke in a husky voice."
    assert attribution_problem(text, "Reed spoke in a husky voice.", "ann_reed", people) == "no_attributed_participant"


# ##################################################################
# verify_items keeps typed provenance and logs every drop with a reason
def test_verify_items_keeps_typed_items_and_logs_drops() -> None:
    raw = [
        {"character_id": "corvin_ashby", "aspect": "pitch", "quote": "His voice was a gravelly bass that filled the room.", "fact": "gravelly bass"},
        {"character_id": "mira", "aspect": "pitch", "quote": "Old Dunstan, the ferryman, had a thin, high-pitched voice.", "fact": "high"},
        {"character_id": "nobody", "aspect": "pitch", "quote": "x", "fact": ""},
        {"character_id": "mira", "aspect": "volume", "quote": "she said in her clipped coastal accent"},
        "garbage",
    ]
    kept, dropped = verify_items(TEXT, raw, "03-chapter_3", PEOPLE)
    assert list(kept) == ["corvin_ashby"]
    item = kept["corvin_ashby"][0]
    assert item == {
        "kind": KIND,
        "aspect": "pitch",
        "chapter": "03-chapter_3",
        "quote": "His voice was a gravelly bass that filled the room.",
        "fact": "gravelly bass",
    }
    assert sorted(d["reason"] for d in dropped) == ["malformed", "malformed", "names_another_character", "unknown_character"]


def test_established_series_names_block_attribution() -> None:
    # an earlier book's character named in the sentence is someone else, even
    # when this chapter's cast does not include them
    text = "Mira listened while Dunstan rasped in his gravelly bass."
    kept, dropped = verify_items(
        text, [{"character_id": "mira", "aspect": "quality", "quote": "Dunstan rasped in his gravelly bass"}], "c1",
        {"mira": "Mira"}, {"dunstan": "Dunstan"},
    )
    assert kept == {} and dropped[0]["reason"] == "names_another_character"


# ##################################################################
# registers: attribute comparison, not per-character string hacks
def test_registers_and_negation() -> None:
    assert registers("a gravelly bass") == {LOW}
    assert registers("a bright, high-pitched soprano") == {HIGH}
    assert registers("a warm tenor") == set()
    assert registers("a deep voice, never shrill") == {LOW}


def test_stated_register_requires_agreement() -> None:
    low = {"aspect": "pitch", "quote": "a gravelly bass"}
    high = {"aspect": "pitch", "quote": "a piping voice"}
    accent = {"aspect": "accent", "quote": "a deep southern drawl"}
    assert stated_register([low]) == (LOW, "a gravelly bass")
    assert stated_register([low, high]) is None
    assert stated_register([accent]) is None


def test_register_violations() -> None:
    stated = [{"aspect": "pitch", "quote": "a gravelly bass"}]
    assert register_violations("A man in his forties with a deep, gravelly bass voice.", stated) == []
    problems = register_violations("A man in his forties with a light, high-pitched voice.", stated)
    assert len(problems) == 2 and "high voice" in problems[0]
    assert register_violations("anything at all", []) == []


def test_merge_is_order_preserving_union() -> None:
    a = {"book": "b1", "chapter": "c1", "quote": "q", "kind": KIND, "aspect": "pitch"}
    b = {"book": "b2", "chapter": "c1", "quote": "q", "kind": KIND, "aspect": "pitch"}
    assert merge([a], [a, b], None) == [a, b]


# ##################################################################
# a word that names one person is a title when it stands before another's name
def test_title_before_another_name_is_not_a_second_person() -> None:
    people = {"harl_wynn": "Old Ferryman Harl Wynn", "tobin": "Tobin"}
    text = "The boats came in. Ferryman Tobin had a rich tenor voice, strong and sure."
    assert attribution_problem(text, "Ferryman Tobin had a rich tenor voice, strong and sure.", "tobin", people) is None
    assert attribution_problem(text, "Ferryman Tobin had a rich tenor voice, strong and sure.", "harl_wynn", people) == "names_another_character"


# ##################################################################
# an invented paraphrase is reported as invented, not as a non-voice statement
def test_invented_quote_reports_not_in_text() -> None:
    assert attribution_problem(TEXT, "deep and gravelly", "corvin_ashby", PEOPLE) == "quote_not_in_text"


# ##################################################################
# a pronoun-subject voice clue followed by a place name in a trailing clause still
# resolves to the preceding named speaker; the trailing place never steals or blocks it.
def test_pronoun_voice_clue_with_trailing_place_name_resolves_to_preceding_speaker() -> None:
    # cast is built as char_id -> [name, *aliases] exactly like attach_voice_evidence does
    people = {"master_robinton": ["Masterharper Robinton", "Robinton"], "menolly": ["Menolly"]}
    # a clean pronoun-subject voice clue whose sentence carries a trailing place name (Benden):
    # the trailing place name must not steal or block the pronoun's antecedent (Robinton).
    text = (
        "Robinton set down his cup. His voice settled back into its normal baritone range, "
        "and he reached for the Benden wine."
    )
    quote = "His voice settled back into its normal baritone range"
    assert attribution_problem(text, quote, "master_robinton", people) is None
    assert attribution_problem(text, quote, "menolly", people) == "pronoun_resolves_elsewhere"


# ##################################################################
# a character's title alias ("Masterharper") identifies him from real prose, no seeding
def test_title_alias_identifies_speaker_from_real_prose() -> None:
    people = {"master_robinton": ["Masterharper Robinton", "Masterharper", "Robinton", "master_harper"], "menolly": ["Menolly"]}
    text = (
        "Another, a velvet-soft, light baritone, rose above the cranky tenor, soothing. "
        "Then the Masterharper's deeper baritone dominated and silenced the others. "
        "Though she couldn't understand what he was saying, his voice lulled her to sleep."
    )
    quote = "the Masterharper's deeper baritone dominated"
    assert attribution_problem(text, quote, "master_robinton", people) is None
    assert attribution_problem(text, quote, "menolly", people) == "names_another_character"
