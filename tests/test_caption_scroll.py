from lingualive.pipeline.agreement import drop_stutter
from lingualive.pipeline.types import Word
from lingualive.ui.overlay import merge_caption_words


def test_a_shorter_guess_does_not_erase_the_line():
    shown = ["she", "ran", "away", "from", "the", "house"]
    assert merge_caption_words(shown, ["I'm"]) == shown + ["I'm"]


def test_words_already_on_screen_are_not_added_again():
    shown = ["she", "ran", "away"]
    assert merge_caption_words(shown, ["ran", "away"]) == shown
    assert merge_caption_words(shown, ["she", "ran"]) == shown


def test_only_the_new_tail_is_appended():
    shown = ["she", "ran", "away"]
    assert merge_caption_words(shown, ["ran", "away", "tonight"]) == shown + ["tonight"]
    assert merge_caption_words(shown, ["she", "ran", "away", "tonight"]) == shown + ["tonight"]


def test_a_rephrased_guess_does_not_repeat_the_line():
    shown = ["Tartar", "it's", "pretty"]
    incoming = ["Tartar", "it's", "Tartar", "and", "the", "only", "thing", "we", "ordered."]
    merged = merge_caption_words(shown, incoming)
    assert merged[:3] == shown
    assert merged.count("Tartar") == 1
    assert "ordered." in merged
    assert merged == ["Tartar", "it's", "pretty", "and", "the", "only", "thing", "we", "ordered."]


def test_a_short_phrase_is_not_pasted_twice():
    shown = ["people", "were", "out", "and", "this"]
    incoming = ["and", "this", "out", "and", "this", "night", "was", "going"]
    merged = merge_caption_words(shown, incoming)
    assert merged == ["people", "were", "out", "and", "this", "night", "was", "going"]
    whole = "people were out and this out and this night was going to be a whole lot more".split()
    assert merge_caption_words([], whole).count("out") == 1


def test_the_same_sentence_does_not_come_back():
    sentence = "people were out and this night was going to be a whole lot more".split()
    assert merge_caption_words(sentence, sentence) == sentence
    assert merge_caption_words(sentence, sentence + ["please"]) == sentence + ["please"]


def test_a_new_sentence_is_still_added():
    shown = ["she", "ran", "away"]
    incoming = ["the", "market", "is", "open", "now"]
    assert merge_caption_words(shown, incoming) == shown + incoming


def test_a_stuttered_phrase_is_kept_once():
    words = [
        Word(part, index * 0.2, index * 0.2 + 0.2)
        for index, part in enumerate("little bit of little bit".split())
    ]
    assert [word.text for word in drop_stutter(words)] == ["little", "bit", "of"]
    tartar = [
        Word(part, index * 0.2, index * 0.2 + 0.2)
        for index, part in enumerate("Tartar it's pretty Tartar it's Tartar and more".split())
    ]
    kept = [word.text for word in drop_stutter(tartar)]
    assert kept.count("Tartar") == 1
    assert "and" in kept and "more" in kept


def test_words_already_on_screen_stay_when_the_next_guess_is_different():
    shown = ["hola", "amigo", "again"]
    merged = merge_caption_words(shown, ["goodbye", "friend"])
    assert merged[:3] == ["hola", "amigo", "again"]
