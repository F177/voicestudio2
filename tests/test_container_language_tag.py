"""Dub audio tracks carry a three-letter language tag (#3129).

MP4 keeps only ISO 639-2 codes; a track tagged "pt" was written with no
language, so a player choosing by language could pick the original instead.
"""
from services.dub_language import container_language_tag


def test_two_letter_and_regional_codes_become_three_letter():
    assert container_language_tag("pt") == "por"
    assert container_language_tag("pt-BR") == "por"
    assert container_language_tag("pt_br") == "por"
    assert container_language_tag("en") == "eng"
    assert container_language_tag("es-AR") == "spa"
    assert container_language_tag("zh") == "zho"


def test_three_letter_codes_pass_through_and_unknowns_are_undetermined():
    assert container_language_tag("por") == "por"
    assert container_language_tag("yue") == "yue"
    assert container_language_tag(None) == "und"
    assert container_language_tag("") == "und"
    assert container_language_tag("und") == "und"
    assert container_language_tag("x1") == "und"
