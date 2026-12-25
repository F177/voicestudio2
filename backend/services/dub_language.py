"""Shared source-language normalization without importing router runtimes."""

from core.language_variants import macrolanguage_of

# Source-language choices exposed by the first-party dub UI, plus every
# language code Whisper can write back after auto-detection. A restored job
# may reuse that detected value as the next upload's override, so rejecting our
# own persisted codes strands otherwise valid dubbing sessions (#1737).
# Keeping this an allow-list still rejects language names and private-use
# BCP-47 tags. Values are normalized to lowercase below.
DUB_SOURCE_LANG_CODES = frozenset({
    "af", "sq", "am", "ar", "hy", "az", "eu", "be", "bn", "bs", "bg",
    "my", "ca", "cmn-hans", "cmn-hant", "hr", "cs", "da", "nl", "en",
    "et", "fi", "fr", "gl", "ka", "de", "el", "gu", "ht", "ha", "haw",
    "he", "hi", "hu", "is", "id", "it", "ja", "jw", "kn", "kk", "km",
    "ko", "ku", "ky", "lo", "la", "lv", "lt", "mk", "ms", "ml", "mt",
    "mi", "mr", "mn", "ne", "no", "ps", "fa", "pl", "pt", "pa", "ro",
    "ru", "sm", "gd", "sr", "sn", "sd", "si", "sk", "sl", "so", "es",
    "su", "sw", "sv", "tg", "ta", "te", "th", "tr", "uk", "ur", "uz",
    "vi", "cy", "xh", "yi", "yo", "zu",
    "as", "ba", "bo", "br", "fo", "lb", "ln", "mg", "nn", "oc", "sa",
    "tk", "tl", "tt", "yue", "zh",
})

_UNKNOWN_VALUES = frozenset({"", "auto", "unknown", "none", "und"})


# Every ASR backend that only accepts Whisper's language table.
WHISPER_ASR_BACKENDS = frozenset({
    "whisperx",
    "faster-whisper",
    "faster-whisper-isolated",
    "mlx-whisper",
    "pytorch-whisper",
    "whisper-cpp",
})


def chunk_language_hint(override: str | None, detected: str | None) -> str | None:
    """Language to transcribe the next chunk in: the user's choice, else what
    the earlier chunks detected.

    Each 30 s chunk used to detect its own language, and a chunk of crowd
    noise and fast speech could come back as another language entirely: the
    second half of an English stand-up short was transcribed as invented
    Welsh and dubbed as such (#3129). A real mid-video language switch is
    rare in dubbing; ``OMNIVOICE_TRANSCRIBE_LOCK_LANGUAGE=0`` restores
    per-chunk detection for those.
    """
    if override:
        return override
    import os

    if os.environ.get("OMNIVOICE_TRANSCRIBE_LOCK_LANGUAGE", "1").strip() == "0":
        return None
    return detected or None


def asr_source_language(source_language: str | None, backend_id: str | None) -> str | None:
    """Adapt a stored dub language to the selected ASR without mutating the job.

    Chinese script choices share Whisper's spoken-language code. Other valid
    dub choices outside Whisper's language table use automatic detection on
    Whisper engines; custom and OpenAI-compatible engines keep their own codes.
    """
    language = "zh" if source_language in ("cmn-hans", "cmn-hant") else source_language or None
    if language and backend_id in WHISPER_ASR_BACKENDS:
        from transformers.models.whisper.tokenization_whisper import LANGUAGES

        if language not in LANGUAGES:
            return None
    return language


# Codes that are valid languages but are not in DUB_SOURCE_LANG_CODES, and
# the dub code they mean. YouTube caption tracks and older ISO 639
# assignments use several of these: ``fil`` is Filipino (``tl`` here),
# ``iw`` is the retired Hebrew code (``he``), ``jv`` is Javanese
# (Whisper writes ``jw``). Arabic varieties (``arb``/``aec``/``arz``/``apc``
# ...) collapse to the macrolanguage ``ar``, the only Arabic code dubbing
# knows, through the shared ``core.language_variants`` table (#3816).
# ISO 639-2/3 codes for a dub language map to that language, never to the
# first two letters of the code.
_CODE_ALIASES = {
    "fil": "tl",
    "iw": "he",
    "ji": "yi",
    "jv": "jw",
    "in": "id",
    "ara": "ar",
    "est": "et",
    "swe": "sv",
    "kan": "kn",
    "kaz": "kk",
    "hye": "hy",
    "arm": "hy",
    "ben": "bn",
    "tgl": "tl",
    "lav": "lv",
    "slo": "sk",
    "slk": "sk",
    "alb": "sq",
    "sqi": "sq",
    "baq": "eu",
    "eus": "eu",
    "bur": "my",
    "mya": "my",
    "chi": "zh",
    "zho": "zh",
    # "zh-yue" is the grandfathered BCP-47 tag for Cantonese; the IANA
    # registry's preferred value is "yue". Without this the longest-prefix
    # walk falls through to "zh" and a Cantonese tag becomes Mandarin
    # (CodeRabbit, #3834).
    "zh-yue": "yue",
    "cze": "cs",
    "ces": "cs",
    "dut": "nl",
    "nld": "nl",
    "fre": "fr",
    "fra": "fr",
    "geo": "ka",
    "kat": "ka",
    "ger": "de",
    "deu": "de",
    "gre": "el",
    "ell": "el",
    "ice": "is",
    "isl": "is",
    "mac": "mk",
    "mkd": "mk",
    "mao": "mi",
    "mri": "mi",
    "may": "ms",
    "msa": "ms",
    "per": "fa",
    "fas": "fa",
    "rum": "ro",
    "ron": "ro",
    "tib": "bo",
    "bod": "bo",
    "wel": "cy",
    "cym": "cy",
    "spa": "es",
    "por": "pt",
    "ita": "it",
    "rus": "ru",
    "jpn": "ja",
    "kor": "ko",
    "hin": "hi",
    # "nb" is Norwegian Bokmål, the written standard Whisper and YouTube
    # report for Norwegian; "no" is the macrolanguage dubbing knows.
    "nb": "no",
}

# Second subtags of a "zh-..." tag that name a distinct spoken Sinitic
# language instead of Mandarin: Hakka, Min (Min Nan), Wu, Gan, Xiang,
# Jinyu. "yue" is not listed: Cantonese is supported via the "zh-yue"
# alias above, and "cmn" is Mandarin itself, so neither falls through
# wrongly. A "zh-<variety>" tag that cannot resolve to a supported code
# must stay unknown instead of falling through to "zh" (CodeRabbit,
# #3834): dubbing Hakka or Min Nan audio as Mandarin would be the same
# wrong-language bug #3821 fixed.
_ZH_VARIETY_SUBTAGS = frozenset({
    "hakka", "min", "nan", "wuu", "gan", "xiang", "hsn", "cjy",
})

# English language names (lowercase, as OpenAI-compatible ASR servers
# report them in ``verbose_json``) -> dub code. Only names that resolve to
# a code in DUB_SOURCE_LANG_CODES are listed; anything else is unknown.
_NAME_ALIASES = {
    "afrikaans": "af",
    "albanian": "sq",
    "amharic": "am",
    "arabic": "ar",
    "standard arabic": "ar",
    "egyptian arabic": "ar",
    "saidi arabic": "ar",
    "algerian arabic": "ar",
    "armenian": "hy",
    "azerbaijani": "az",
    "basque": "eu",
    "belarusian": "be",
    "bengali": "bn",
    "bosnian": "bs",
    "bulgarian": "bg",
    "burmese": "my",
    # "myanmar" is the country name some OpenAI-compatible ASR servers
    # report for Burmese; the old two-letter cut also resolved it to "my",
    # so dropping it would strand Burmese batch jobs (Greptile P1, #3834).
    "myanmar": "my",
    "catalan": "ca",
    "chinese": "zh",
    "mandarin": "zh",
    "mandarin chinese": "zh",
    "cantonese": "yue",
    "croatian": "hr",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "estonian": "et",
    "finnish": "fi",
    "french": "fr",
    "galician": "gl",
    "georgian": "ka",
    "german": "de",
    "greek": "el",
    "gujarati": "gu",
    "haitian creole": "ht",
    "haitian": "ht",
    "hausa": "ha",
    "hawaiian": "haw",
    "hebrew": "he",
    "hindi": "hi",
    "hungarian": "hu",
    "icelandic": "is",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "javanese": "jw",
    "kannada": "kn",
    "kazakh": "kk",
    "khmer": "km",
    "korean": "ko",
    "kurdish": "ku",
    "kyrgyz": "ky",
    "lao": "lo",
    "latin": "la",
    "latvian": "lv",
    "lithuanian": "lt",
    "macedonian": "mk",
    "malay": "ms",
    "malayalam": "ml",
    "maltese": "mt",
    "maori": "mi",
    "marathi": "mr",
    "mongolian": "mn",
    "nepali": "ne",
    "norwegian": "no",
    "pashto": "ps",
    "persian": "fa",
    "farsi": "fa",
    "polish": "pl",
    "portuguese": "pt",
    "punjabi": "pa",
    "romanian": "ro",
    "russian": "ru",
    "samoan": "sm",
    "scottish gaelic": "gd",
    "serbian": "sr",
    "shona": "sn",
    "sindhi": "sd",
    "sinhala": "si",
    "sinhalese": "si",
    "slovak": "sk",
    "slovenian": "sl",
    "somali": "so",
    "spanish": "es",
    "sundanese": "su",
    "swahili": "sw",
    "swedish": "sv",
    "tajik": "tg",
    "tamil": "ta",
    "telugu": "te",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "urdu": "ur",
    "uzbek": "uz",
    "vietnamese": "vi",
    "welsh": "cy",
    "xhosa": "xh",
    "yiddish": "yi",
    "yoruba": "yo",
    "zulu": "zu",
    "assamese": "as",
    "bashkir": "ba",
    "tibetan": "bo",
    "breton": "br",
    "faroese": "fo",
    "luxembourgish": "lb",
    "lingala": "ln",
    "malagasy": "mg",
    "occitan": "oc",
    "sanskrit": "sa",
    "turkmen": "tk",
    "tagalog": "tl",
    "filipino": "tl",
    "tatar": "tt",
}


def detected_source_language(value: str | None) -> str | None:
    """Normalize an ASR / caption language to a dub source code.

    Accepts a dub code (``en``, ``yue``, ``cmn-hans``), a BCP-47 tag
    (``yue-HK``, ``nl_NL``, ``pt-BR``), a legacy / ISO 639-2/3 code
    (``fil``, ``iw``, ``jv``, ``est``) or an English language name
    (``estonian``, ``spanish``). Returns the dub code, or ``None`` when
    the language is unknown.

    A value must never become a *different* language: truncating to two
    letters turned ``estonian`` into Spanish (``es``), ``swedish`` into
    Swahili (``sw``) and ``fil`` into Finnish (``fi``) (#3821), so
    unrecognized values now return ``None`` instead of a two-letter cut.
    """
    if not isinstance(value, str):
        return None
    text = " ".join(value.strip().lower().split())
    if not text:
        return None
    # A name with spaces ("standard arabic", "haitian creole") is a name,
    # never a code: resolve it whole, or admit it is unknown.
    if " " in text:
        return _NAME_ALIASES.get(text) or _vocabulary_language(text)
    code = text.replace("_", "-")
    if code in _UNKNOWN_VALUES:
        return None
    if code in DUB_SOURCE_LANG_CODES:
        return code
    # A tag with extra subtags resolves to its longest supported prefix:
    # "cmn-Hans-CN" and "cmn-hans_CN" both mean "cmn-hans" (the old
    # underscore split resolved the latter the same way). Taking only the
    # primary subtag would give "cmn", which dubbing does not know, and
    # strand the job (CodeRabbit, #3834).
    parts = code.split("-")
    for end in range(len(parts), 0, -1):
        prefix = "-".join(parts[:end])
        if prefix in DUB_SOURCE_LANG_CODES:
            # A "zh-<variety>" tag must not fall through to "zh": the
            # varieties in _ZH_VARIETY_SUBTAGS are distinct spoken
            # languages the dub service does not support, so the tag is
            # unknown rather than Mandarin. Longer prefixes win first, so
            # "zh-yue" still resolves to "yue" via _CODE_ALIASES above.
            # The variety need not be the second subtag: script and region
            # subtags come first ("zh-hant-hakka", "zh-tw-hakka"), so scan
            # every subtag until the first extension or private-use
            # singleton ("x", "u", ...), after which subtags are not
            # language varieties (CodeRabbit, #3834).
            if prefix == "zh":
                for part in parts[1:]:
                    if len(part) == 1:  # Extension or private-use singleton.
                        break
                    if part in _ZH_VARIETY_SUBTAGS:
                        return None
            return prefix
        alias = _CODE_ALIASES.get(prefix) or macrolanguage_of(prefix)
        if alias is not None:
            return alias
    # Names match whole: "myanmar-english" is English, not Burmese.
    return _NAME_ALIASES.get(code) or _vocabulary_language(code)


def _vocabulary_language(name: str) -> str | None:
    """A whole language name from the bundled picker vocabulary ("kirghiz",
    "panjabi", "moroccan arabic", "portuguese (brazil)") as its dub code,
    or ``None``. Only a code that is, or explicitly means, a dub language
    counts, so a known name never turns into a neighbouring language."""
    from core.language_variants import VARIANT_CODES
    from omnivoice.utils.lang_map import LANG_NAME_TO_ID

    code = VARIANT_CODES.get(name) or LANG_NAME_TO_ID.get(name)
    if code is None:
        return None
    if code in DUB_SOURCE_LANG_CODES:
        return code
    return _CODE_ALIASES.get(code) or macrolanguage_of(code)



#: ISO 639-1 → ISO 639-2/T for container language tags. MP4 keeps only
#: three-letter codes: a dub tagged "pt" was written with no language at all,
#: so players choosing a track by language could pick the original (#3129).
_ISO639_2 = {
    "af": "afr", "am": "amh", "ar": "ara", "az": "aze", "be": "bel", "bg": "bul",
    "bn": "ben", "bo": "bod", "bs": "bos", "ca": "cat", "cs": "ces", "cy": "cym",
    "da": "dan", "de": "deu", "el": "ell", "en": "eng", "es": "spa", "et": "est",
    "eu": "eus", "fa": "fas", "fi": "fin", "fil": "fil", "fr": "fra", "ga": "gle",
    "gl": "glg", "gu": "guj", "ha": "hau", "he": "heb", "hi": "hin", "hr": "hrv",
    "hu": "hun", "hy": "hye", "id": "ind", "is": "isl", "it": "ita", "ja": "jpn",
    "jw": "jav", "jv": "jav", "ka": "kat", "kk": "kaz", "km": "khm", "kn": "kan",
    "ko": "kor", "ku": "kur", "ky": "kir", "lo": "lao", "lt": "lit", "lv": "lav",
    "mi": "mri", "mk": "mkd", "ml": "mal", "mn": "mon", "mr": "mar", "ms": "msa",
    "mt": "mlt", "my": "mya", "ne": "nep", "nl": "nld", "no": "nor", "nb": "nob",
    "pa": "pan", "pl": "pol", "ps": "pus", "pt": "por", "ro": "ron", "ru": "rus",
    "si": "sin", "sk": "slk", "sl": "slv", "so": "som", "sq": "sqi", "sr": "srp",
    "sv": "swe", "sw": "swa", "ta": "tam", "te": "tel", "th": "tha", "tl": "tgl",
    "tr": "tur", "uk": "ukr", "ur": "urd", "uz": "uzb", "vi": "vie", "xh": "xho",
    "yi": "yid", "yo": "yor", "yue": "yue", "zh": "zho", "zu": "zul",
}


def container_language_tag(code: str | None) -> str:
    """Three-letter language tag for an audio track ("pt-BR" → "por").

    Unknown or empty codes give "und", which every container accepts.
    """
    raw = str(code or "").strip().lower().replace("_", "-")
    if len(raw) == 3 and raw.isalpha() and raw not in _ISO639_2:
        return raw  # already a three-letter code
    base = raw.split("-")[0]
    return _ISO639_2.get(raw) or _ISO639_2.get(base) or "und"
