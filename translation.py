#!/usr/bin/env python3
"""Bounded, local CPU article translation for GitHub Actions; no inference API.

Models are downloaded once, converted to CTranslate2 int8, then run locally.
Model author: University of Helsinki Language Technology Research Group.
zh-en CC BY 4.0: https://huggingface.co/Helsinki-NLP/opus-mt-zh-en
en-ar Apache 2.0: https://huggingface.co/Helsinki-NLP/opus-mt-en-ar
Model cards are retained beside each converted model. Conversion changes the
weight representation to int8; this does not imply endorsement by the authors.
Arabic is translated via English with the model's required >>ara<< language tag.

The document format preserves fields, ordered sections and paragraph breaks.
Chinese text is translated to English, then to Arabic. Optional literal
terminology and reviewed strings are supplied with the edition.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from decimal import Decimal
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request


MODELS = {
    "zh-en": {"repo": "Helsinki-NLP/opus-mt-zh-en", "revision": "cf109095479db38d6df799875e34039d4938aaa6", "license": "CC-BY-4.0"},
    "en-ar": {"repo": "Helsinki-NLP/opus-mt-en-ar", "revision": "03087980e8ce753d64b3248ed0a912444545b840", "license": "Apache-2.0"},
}
ALGORITHM_VERSION = "opus-cpu-int8-v4"
PROVIDER = "opus-mt/" + ALGORITHM_VERSION + ":" + ":".join(m["revision"] for m in MODELS.values())
USER_AGENT = "Multilingual-Editions/1.0"
HAN = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
ARABIC = re.compile("[\u0620-\u064a\u066e-\u06d3\u06fa-\u06ff\u0750-\u077f\u08a0-\u08c9]")
NUMBERS = re.compile(r"\d+(?:[.,]\d+)*(?:%|％)?")
OUTPUT_NUMBERS = re.compile(r"\d+(?:[.,٫٬]\d+)*(?:[ \t]*[%％٪])?")
SENTENCES = re.compile(r"(?<=[。！？；;])|(?<=[.!?])(?=\s|$)")
RETRY_HTTP = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
MAX_MODEL_BYTES = 1024 * 1024 * 1024
MAX_RESULT_BYTES = 32 * 1024 * 1024
QUALITY_ATTEMPTS = 2

GLOSSARY = {"zh-en": [], "en-ar": []}
SPECIAL_COPY = {}
RULES = {"en": [], "ar": []}
FORBIDDEN = {"en": [], "ar": []}


def literal(text, whole=False, insensitive=True):
    if not isinstance(text, str) or not text or len(text) > 512:
        raise ValidationError("invalid_term")
    expr = re.escape(text)
    if whole:
        expr = r"(?<![A-Za-z])" + expr + r"(?![A-Za-z])"
    return re.compile(expr, re.I if insensitive else 0)


def configure(terms):
    """Read per-edition terminology as literal strings, never expressions."""
    if set(terms) != {"glossary", "reviewed", "rules", "forbidden"}:
        raise ValidationError("unknown_policy_fields")
    if len(json.dumps(terms)) > 512000:
        raise ValidationError("policy_too_large")
    for pair in GLOSSARY:
        GLOSSARY[pair] = [(literal(term, boundary, pair == "en-ar"), value)
                          for term, value, boundary in terms["glossary"][pair]]
    for lang in RULES:
        clauses = []
        for sources, accepted, aliases, replacement, whole in terms["rules"][lang]:
            if not sources or not accepted or not isinstance(replacement, str):
                raise ValidationError("invalid_replacement")
            hit = [literal(text, whole and text.isascii(), lang == "ar") for text in sources]
            allow = [literal(text, whole, not (whole and text.isupper())) for text in accepted]
            fix = [literal(text, text.isascii()) for text in aliases]
            clauses.append((hit, allow, fix, replacement))
        RULES[lang] = clauses
        FORBIDDEN[lang] = [literal(word, True) for word in terms["forbidden"][lang]]
    SPECIAL_COPY.clear()
    SPECIAL_COPY.update(terms["reviewed"])


class ValidationError(ValueError):
    pass


class BudgetExpired(RuntimeError):
    pass


def quality_warning(error):
    """Copy quality can be delivered; missing data and invalid structure cannot."""
    code = str(error)
    return code.startswith("glossary_") or code in {
        "numeric_integrity", "untranslated_chinese", "source_echo", "wrong_target_script",
        "paragraph_count", "abridged_paragraph",
    }


def site_rejection(error):
    """Extract only known server validation labels, never arbitrary response text."""
    if error.code != 422:
        return None
    try:
        payload = json.loads(error.read(2048))
        message = payload.get("error", "")
    except (ValueError, TypeError, AttributeError):
        return None
    finally:
        error.close()
    allowed = r"Translation (?:field missing or invented|numeric integrity|contains untranslated Chinese|section abridged|brand identity changed): (?:title|summary|author|tags\.\d+|sections\.\d+\.(?:heading|text|takeaway))"
    fixed = {"Translation shape mismatch", "Translation section missing", "Translation body missing", "Translation paragraphs omitted",
             "Translation target language mismatch: ar", "Translation below long-form publishing standard: en", "Translation below long-form publishing standard: ar",
             "Translation source changed", "Translation job not found", "Translation receipt could not be saved"}
    if isinstance(message, str) and (message in fixed or re.fullmatch(allowed, message)):
        return ValidationError("server: " + message)
    return None


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def safe_error(error):
    # Do not put HTTP bodies, credentials, source text or URLs in Actions logs.
    result = {"errorType": type(error).__name__}
    if isinstance(error, urllib.error.HTTPError):
        result["httpStatus"] = error.code
    if isinstance(error, (ValidationError, BudgetExpired)):
        result["reason"] = str(error)
    return result


def source_shape(projection):
    if not isinstance(projection, dict) or set(projection) != {"title", "summary", "author", "tags", "sections"}:
        raise ValidationError("projection_shape")
    if not all(isinstance(projection[k], str) for k in ("title", "summary", "author")):
        raise ValidationError("projection_text_fields")
    if not isinstance(projection["tags"], list) or not all(isinstance(v, str) for v in projection["tags"]):
        raise ValidationError("projection_tags")
    if not isinstance(projection["sections"], list):
        raise ValidationError("projection_sections")
    for section in projection["sections"]:
        if not isinstance(section, dict) or not {"heading", "text"} <= set(section) or set(section) - {"heading", "text", "takeaway"}:
            raise ValidationError("projection_section_shape")
        if not all(isinstance(v, str) for v in section.values()):
            raise ValidationError("projection_section_fields")
    return projection


def valid_job(job):
    if not isinstance(job, dict) or not isinstance(job.get("id"), str) or not job["id"] or job.get("language") not in ("en", "ar"):
        raise ValidationError("queue_job_shape")
    if not isinstance(job.get("sourceHash"), str) or not re.fullmatch(r"[a-f0-9]{64}", job["sourceHash"]):
        raise ValidationError("queue_source_hash")
    source_shape(job.get("projection"))
    return job


def number_key(value):
    converted = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in value)
    return converted.translate(str.maketrans({"٫": ".", "٬": ",", "٪": "%", "％": "%"})).replace(" ", "").replace("\t", "")


def protect_numbers(source, pair):
    """Retry format that preserves exact values through the translation model.

    Date and quantity units are protected together, so the model cannot silently
    rescale a Chinese hundred-million unit or spell a month as a missing number.
    Every marker must survive exactly once; changed/dropped markers still fail.
    """
    literals = {}
    def literal(value):
        # Letters only: marker indices must not become invented article numbers.
        suffix = ""
        index = len(literals)
        while True:
            suffix = chr(65 + index % 26) + suffix
            index = index // 26 - 1
            if index < 0:
                break
        token = "QZX" + suffix
        if token in source:
            raise ValidationError("source_marker_collision")
        literals[token] = value
        return token
    date = re.compile(r"(\d{4})年(?:(\d{1,2})月(?:(\d{1,2})[日号])?)?")
    protected = date.sub(lambda m: literal("-".join(v for v in m.groups() if v is not None)), source)
    if pair == "zh-en":
        units = {"万亿": "trillion", "千万": "ten million", "百万": "million", "十万": "hundred thousand", "亿": "hundred million", "万": "ten thousand"}
        protected = re.sub(r"(\d+(?:[.,]\d+)*)(万亿|千万|百万|十万|亿|万)", lambda m: literal(m[1] + " " + units[m[2]]), protected)
    elif pair == "en-ar":
        units = {"hundred million": "مئة مليون", "ten thousand": "عشرة آلاف", "ten million": "عشرة ملايين", "hundred thousand": "مئة ألف", "million": "مليون", "trillion": "تريليون"}
        protected = re.sub(r"(\d+(?:[.,]\d+)*) (hundred million|ten thousand|ten million|hundred thousand|million|trillion)", lambda m: literal(m[1] + " " + units[m[2]]), protected)
    numbers = {}
    def number(match):
        token = str(73126051 + len(numbers))
        if token in source:
            raise ValidationError("source_marker_collision")
        numbers[token] = match.group()
        return token
    protected = NUMBERS.sub(number, protected)
    def restore(translated):
        # Normalize digit glyphs/grouping only for our known integer sentinels.
        def unmask(match):
            key = number_key(match.group()).replace(",", "")
            if key in numbers:
                return key
            return match.group()
        translated = OUTPUT_NUMBERS.sub(unmask, translated)
        for token, original in numbers.items():
            if len(re.findall(r"(?<!\d)" + token + r"(?!\d)", translated)) != 1:
                raise ValidationError("numeric_marker_not_preserved")
            translated = re.sub(r"(?<!\d)" + token + r"(?!\d)", lambda _: original, translated)
        for token in sorted(literals, key=len, reverse=True):
            if len(re.findall(r"(?<![A-Z])" + token + r"(?![A-Z])", translated)) != 1:
                raise ValidationError("literal_marker_not_preserved")
            translated = re.sub(r"(?<![A-Z])" + token + r"(?![A-Z])", lambda _, value=literals[token]: value, translated)
        if re.search(r"\bQZX[A-Z]+\b", translated):
            raise ValidationError("unresolved_literal_marker")
        return translated
    return protected, restore


def protect_glossary(source, pair):
    """Normalize a small set of source terms to canonical target wording.

    Opaque markers are unreliable with this seq2seq model (especially in short
    titles), so the canonical wording is supplied directly and then checked by
    validate_glossary against the original source.
    """
    protected = source
    for pattern, canonical in GLOSSARY[pair]:
        protected = pattern.sub(lambda _: canonical, protected)
    return protected, lambda value: value


def naturalize_numbers(source, pair):
    """Make a final numeric retry readable to a seq2seq model without opaque tokens."""
    if pair != "zh-en":
        return source
    months = {"1": "January", "2": "February", "3": "March", "4": "April", "5": "May", "6": "June",
              "7": "July", "8": "August", "9": "September", "10": "October", "11": "November", "12": "December"}
    def date(match):
        year, month, day = match.groups()
        return f"{year} {months.get(month, month)} {day or ''}".strip()
    value = re.sub(r"(\d{4})年(\d{1,2})月(?:(\d{1,2})[日号])?", date, source)
    units = {"万亿": "trillion", "千万": "ten million", "百万": "million", "十万": "hundred thousand", "亿": "hundred million", "万": "ten thousand"}
    return re.sub(r"(\d+(?:[.,]\d+)*)(万亿|千万|百万|十万|亿|万)", lambda m: m[1] + " " + units[m[2]], value)


def validate_glossary(source, translated, language):
    for triggers, required, _, _ in RULES[language]:
        if any(p.search(source) for p in triggers) and not any(p.search(translated) for p in required):
            raise ValidationError("glossary_missing_term")
    if any(p.search(translated) for p in FORBIDDEN[language]):
        raise ValidationError("glossary_known_inversion")
    return translated


def repair_glossary(source, translated, language):
    for triggers, required, aliases, replacement in RULES[language]:
        if not replacement or not any(p.search(source) for p in triggers):
            continue
        if aliases:
            combined = re.compile("|".join(pattern.pattern for pattern in aliases), re.I)
            translated = combined.sub(lambda _: replacement, translated)
        if not any(p.search(translated) for p in required):
            translated = replacement + ": " + translated
    return translated


def restore_number_spelling(source, translated):
    """Normalize digit glyphs while preserving equivalent scaled quantities.

    Restore source spelling only for unscaled values. A translated coefficient
    such as 200 million must not be replaced with the source's 2 hundred
    million, nor rejected before the magnitude-aware validation can run.
    """
    normalized_source = OUTPUT_NUMBERS.sub(lambda match: number_key(match.group()), source)
    normalized = OUTPUT_NUMBERS.sub(lambda match: number_key(match.group()), translated)
    if numeric_magnitudes(normalized_source) != numeric_magnitudes(normalized):
        raise ValidationError("numeric_integrity")
    source_spans = [match.span() for match in SCALED_NUMBER.finditer(source)]
    translated_spans = [match.span() for match in SCALED_NUMBER.finditer(normalized)]
    def in_scaled(match, spans):
        return any(start <= match.start() < end for start, end in spans)
    spellings = defaultdict(deque)
    for match in NUMBERS.finditer(source):
        if not in_scaled(match, source_spans):
            spellings[number_key(match.group())].append(match.group())
    def restore(match):
        if in_scaled(match, translated_spans):
            return match.group()
        return spellings[number_key(match.group())].popleft()
    return OUTPUT_NUMBERS.sub(restore, normalized)


def invariant_label(text):
    # A source acronym, Latin personal/brand name or number need not be invented
    # into a different language. This exception cannot admit any Chinese source.
    return bool(text.strip()) and not HAN.search(text) and not ARABIC.search(text) and bool(re.fullmatch(r"[A-Z0-9\s&+./%％()'’:_-]+", text.strip()))


def validate_field_presence(source, translated):
    if not isinstance(translated, str) or bool(source.strip()) != bool(translated.strip()):
        raise ValidationError("empty_or_invented_field")


# Compare magnitudes as well as digits: 2 亿 = 200 million.
# Keep non-scaled values and percentages in the same multiset, so omitted dates,
# changed percentages and unexplained new figures still fail the integrity gate.
SCALE_FACTORS = {
    "万亿": 10**12, "千万": 10**7, "百万": 10**6, "十万": 10**5, "亿": 10**8, "万": 10**4,
    "hundred million": 10**8, "ten million": 10**7, "hundred thousand": 10**5,
    "ten thousand": 10**4, "trillion": 10**12, "billion": 10**9, "million": 10**6, "thousand": 10**3,
    "مئة مليون": 10**8, "مائة مليون": 10**8, "عشرة ملايين": 10**7,
    "مئة ألف": 10**5, "عشرة آلاف": 10**4, "تريليون": 10**12, "مليار": 10**9, "مليون": 10**6,
}
SCALED_NUMBER = re.compile(
    r"(\d+(?:[.,]\d+)*)(?:[ \t-]*)(" + "|".join(map(re.escape, sorted(SCALE_FACTORS, key=len, reverse=True))) + r")(?![A-Za-z\u0600-\u0669\u066b-\u06ff])(?:[ \t]*([%％٪]))?", re.I
)


def numeric_magnitudes(value):
    quantities = []
    def scaled(match):
        if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", match[1]):
            raise ValidationError("numeric_integrity")
        quantities.append(("scaled-percent" if match[3] else "scaled", Decimal(match[1].replace(",", "")) * SCALE_FACTORS[match[2].lower()]))
        return " "
    remaining = SCALED_NUMBER.sub(scaled, value)
    # Unscaled tokens retain the existing exact spelling check.
    quantities.extend(("literal", item) for item in NUMBERS.findall(remaining))
    return Counter(quantities)


def validate_field(source, translated, language, *, paragraph=False):
    validate_field_presence(source, translated)
    if not source.strip():
        return translated
    validate_glossary(source, translated, language)
    if HAN.search(translated):
        raise ValidationError("untranslated_chinese")
    if numeric_magnitudes(source) != numeric_magnitudes(translated):
        raise ValidationError("numeric_integrity")
    if HAN.search(source) and source.strip() == translated.strip():
        raise ValidationError("source_echo")
    letters = [c for c in translated if c.isalpha()]
    if letters and language == "ar" and not invariant_label(source):
        arabic = len(ARABIC.findall(translated))
        if arabic < 1 or (len(letters) >= 30 and arabic / len(letters) < .35):
            raise ValidationError("wrong_target_script")
    if letters and language == "en" and (ARABIC.search(translated) or not re.search("[A-Za-z]", translated)):
        raise ValidationError("wrong_target_script")
    if paragraph:
        if len(re.split(r"\n\s*\n", source.strip())) != len(re.split(r"\n\s*\n", translated.strip())):
            raise ValidationError("paragraph_count")
        source_han = len(HAN.findall(source))
        words = re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*", translated, re.UNICODE)
        if source_han >= 120 and len(words) < int(source_han * .3 + .999):
            raise ValidationError("abridged_paragraph")
    return translated


def validate_projection_structure(source, translation):
    source_shape(source)
    source_shape(translation)
    if len(source["tags"]) != len(translation["tags"]) or len(source["sections"]) != len(translation["sections"]):
        raise ValidationError("array_length")
    for key in ("title", "summary", "author"):
        validate_field_presence(source[key], translation[key])
    for original, translated in zip(source["tags"], translation["tags"]):
        validate_field_presence(original, translated)
    for original, translated in zip(source["sections"], translation["sections"]):
        if set(original) != set(translated):
            raise ValidationError("section_fields")
        for key in original:
            validate_field_presence(original[key], translated[key])
        if not translated["text"].strip():
            raise ValidationError("empty_body")


def validate_projection(source, translation, language):
    validate_projection_structure(source, translation)
    for key in ("title", "summary", "author"):
        validate_field(source[key], translation[key], language, paragraph=True)
    for original, translated in zip(source["tags"], translation["tags"]):
        validate_field(original, translated, language)
    for original, translated in zip(source["sections"], translation["sections"]):
        if set(original) != set(translated):
            raise ValidationError("section_fields")
        for key in original:
            validate_field(original[key], translated[key], language, paragraph=True)
    return translation


def split_sized(text, token_count, limit=180):
    """Sentence boundaries first, then punctuation/character cuts; never truncate."""
    chunks = []
    for sentence in SENTENCES.split(text):
        if not sentence.strip():
            continue
        pending = [sentence.strip()]
        while pending:
            piece = pending.pop(0)
            if token_count(piece) <= limit:
                chunks.append(piece)
                continue
            if len(piece) < 2:
                raise ValidationError("tokenization_limit")
            midpoint = len(piece) // 2
            boundaries = [m.end() for m in re.finditer(r"[,，、:：\s]", piece) if len(piece) // 4 < m.end() < len(piece) * 3 // 4]
            cut = min(boundaries, key=lambda p: abs(p - midpoint)) if boundaries else midpoint
            # Never split a number or silently change its representation.
            for number in NUMBERS.finditer(piece):
                if number.start() < cut < number.end():
                    cut = number.start() or number.end()
                    break
            if cut <= 0 or cut >= len(piece):
                raise ValidationError("unsplittable_token_sequence")
            pending[0:0] = [part.strip() for part in (piece[:cut], piece[cut:]) if part.strip()]
    return chunks


class LocalModels:
    def __init__(self, cache, deadline):
        self.cache = Path(cache)
        if sum(x.stat().st_size for x in self.cache.rglob("*") if x.is_file()) > MAX_MODEL_BYTES:
            raise ValidationError("model_cache_size_limit")
        self.deadline = deadline
        self.loaded = {}
        self.digit_tokens = {}

    def check_budget(self):
        if time.monotonic() >= self.deadline:
            raise BudgetExpired("processing_time_limit")

    def load(self, pair):
        self.check_budget()
        if pair in self.loaded:
            return self.loaded[pair]
        import ctranslate2
        from huggingface_hub import snapshot_download
        from transformers import MarianTokenizer

        model = MODELS[pair]
        destination = self.cache / (pair + "-" + model["revision"])
        if not (destination / "complete.json").exists():
            self.cache.mkdir(parents=True, exist_ok=True)
            # Both download and conversion staging are excluded from saved caches.
            with tempfile.TemporaryDirectory(prefix="opus-convert-") as temporary:
                source = Path(temporary) / "source"
                converted = Path(temporary) / "converted"
                snapshot_download(model["repo"], revision=model["revision"], local_dir=str(source),
                                  allow_patterns=["config.json", "generation_config.json", "pytorch_model.bin", "source.spm", "target.spm", "vocab.json", "tokenizer_config.json", "README.md"])
                self.check_budget()
                ctranslate2.converters.TransformersConverter(str(source), trust_remote_code=False).convert(str(converted), quantization="int8")
                MarianTokenizer.from_pretrained(str(source), local_files_only=True).save_pretrained(str(converted / "tokenizer"))
                shutil.copy2(source / "README.md", converted / "MODEL_CARD.md")
                atomic_json(converted / "complete.json", {**model, "conversion": "CTranslate2 4.6.3 int8", "attribution": "University of Helsinki Language Technology Research Group"})
                if destination.exists():
                    shutil.rmtree(destination)
                shutil.move(str(converted), destination)
            if sum(p.stat().st_size for p in self.cache.rglob("*") if p.is_file()) > MAX_MODEL_BYTES:
                raise ValidationError("model_cache_size_limit")
        tokenizer = MarianTokenizer.from_pretrained(str(destination / "tokenizer"), local_files_only=True)
        translator = ctranslate2.Translator(str(destination), device="cpu", compute_type="int8", inter_threads=1,
                                            intra_threads=min(4, os.cpu_count() or 2))
        self.loaded[pair] = tokenizer, translator
        self.digit_tokens[pair] = [[token] for token in tokenizer.get_vocab() if any(c.isdecimal() for c in token)]
        return tokenizer, translator

    def token_count(self, text, pair):
        tokenizer, _ = self.load(pair)
        return len(tokenizer.encode((">>ara<< " if pair == "en-ar" else "") + text))

    def translate(self, text, pair, attempt=0):
        self.check_budget()
        tokenizer, translator = self.load(pair)
        if pair == "en-ar" and len(text) < 80:
            # OPUS interprets isolated hyphenated UN headings as numbered list
            # entries. Separate compound words before decoding; retain meaning,
            # quantities and punctuation instead of stripping generated labels.
            text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", text)
        tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode((">>ara<< " if pair == "en-ar" else "") + text))
        if len(tokens) > 240:
            raise ValidationError("input_token_limit")
        result = translator.translate_batch([tokens], beam_size=4,
                                            max_input_length=0, max_decoding_length=512, return_end_token=True,
                                            # OPUS en-ar can prefix short headings
                                            # with a hallucinated UN list number.
                                            # Constrain decoding before generation;
                                            # never remove a number from its output.
                                            suppress_sequences=self.digit_tokens[pair] if not NUMBERS.search(text) else None)[0]
        output = result.hypotheses[0]
        if not output or output[-1] != tokenizer.eos_token:
            raise ValidationError("decoding_truncated")
        return tokenizer.decode(tokenizer.convert_tokens_to_ids(output), skip_special_tokens=True).strip()


class TranslationCache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, kind, source, language, source_hash):
        return self.root / (digest([ALGORITHM_VERSION, MODELS, kind, source_hash, language, source]) + ".json")

    def get(self, kind, source, language, source_hash):
        file = self.key(kind, source, language, source_hash)
        if not file.exists():
            return None
        try:
            result = json.loads(file.read_text(encoding="utf-8"))["translation"]
            if kind == "projection":
                validate_projection(source, result, language)
            else:
                validate_field(source, result, language, paragraph=True)
            return result
        except (ValueError, KeyError, TypeError):
            file.unlink(missing_ok=True)
            return None

    def put(self, kind, source, language, source_hash, translation):
        atomic_json(self.key(kind, source, language, source_hash), {"translation": translation})
        self.prune()

    def prune(self):
        files = sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        size = 0
        for file in files:
            size += file.stat().st_size
            if size > MAX_RESULT_BYTES:
                file.unlink()


class ProjectionTranslator:
    def __init__(self, engine, cache):
        self.engine, self.cache = engine, cache
        self.quality_fallback = False

    def stage(self, source, pair, source_hash):
        language = "en" if pair == "zh-en" else "ar"
        cached = self.cache.get("field", source, language, source_hash)
        if cached is not None:
            return cached
        if not source.strip():
            return source
        if (pair == "zh-en" and not HAN.search(source)) or invariant_label(source):
            return validate_field(source, source, language, paragraph=True)
        paragraphs = re.split(r"(\n[ \t]*\n+)", source)
        output = []
        for index, paragraph in enumerate(paragraphs):
            if index % 2 or not paragraph.strip():
                output.append(paragraph)
                continue
            translated = []
            for chunk_index, chunk in enumerate(split_sized(paragraph, lambda value: self.engine.token_count(value, pair))):
                self.engine.check_budget()
                accepted = self.cache.get("chunk", chunk, language, source_hash)
                if accepted is None:
                    last = None
                    last_candidate = None
                    for attempt in range(QUALITY_ATTEMPTS):
                        try:
                            if attempt == 1:
                                material, restore_numbers = protect_numbers(chunk, pair)
                                material, restore_glossary = protect_glossary(material, pair)
                            else:
                                material, restore_glossary = protect_glossary(chunk, pair)
                                restore_numbers = lambda value: value
                            candidate = self.engine.translate(material, pair, attempt)
                            candidate = restore_glossary(candidate)
                            candidate = repair_glossary(chunk, candidate, language)
                            candidate = restore_numbers(candidate)
                            # Never deliver unresolved numeric placeholders if the
                            # cheaper second attempt cannot restore its sentinels.
                            last_candidate = candidate
                            candidate = restore_number_spelling(chunk, candidate)
                            accepted = validate_field(chunk, candidate, language, paragraph=True)
                            self.cache.put("chunk", chunk, language, source_hash, accepted)
                            break
                        except ValidationError as error:
                            last = error
                    if accepted is None:
                        # A free model can remain imperfect after two checks.
                        # Keep its last restored non-empty output and let the
                        # server record a visible qualityFallback receipt so
                        # the article can still be indexed and improved later.
                        accepted = (last_candidate or "").strip() or chunk.strip()
                        self.quality_fallback = True
                translated.append(accepted)
            output.append(" ".join(translated))
        result = "".join(output)
        validate_field_presence(source, result)
        if not self.quality_fallback:
            try:
                validate_field(source, result, language, paragraph=True)
            except ValidationError as error:
                if not quality_warning(error):
                    raise
                self.quality_fallback = True
            else:
                self.cache.put("field", source, language, source_hash, result)
        return result

    def translate_numeric_segments(self, source, pair):
        language = "en" if pair == "zh-en" else "ar"
        pieces = []
        cursor = 0
        for match in NUMBERS.finditer(source):
            prose = source[cursor:match.start()]
            if prose:
                material, restore = protect_glossary(prose, pair)
                decoded = restore(self.engine.translate(material, pair, 3))
                decoded = repair_glossary(prose, decoded, language)
                validate_field(prose, decoded, language)
                pieces.append(decoded)
            pieces.append(match.group())
            cursor = match.end()
        prose = source[cursor:]
        if prose:
            material, restore = protect_glossary(prose, pair)
            decoded = restore(self.engine.translate(material, pair, 3))
            decoded = repair_glossary(prose, decoded, language)
            validate_field(prose, decoded, language)
            pieces.append(decoded)
        return "".join(pieces)

    def field(self, source, language, source_hash):
        special = SPECIAL_COPY.get(source, {}).get(language)
        if special is not None:
            try:
                validate_field(source, special, language, paragraph=True)
            except ValidationError:
                self.quality_fallback = True
            return special
        english = self.stage(source, "zh-en", source_hash)
        return english if language == "en" else self.stage(english, "en-ar", source_hash)

    def translate(self, job):
        source, language, source_hash = job["projection"], job["language"], job["sourceHash"]
        self.quality_fallback = False
        cached = self.cache.get("projection", source, language, source_hash)
        if cached is not None:
            return cached
        result = copy.deepcopy(source)
        def field_at(value, path):
            try:
                return self.field(value, language, source_hash)
            except ValidationError as error:
                raise ValidationError(f"{error} field={path}") from None
        for key in ("title", "summary", "author"):
            result[key] = field_at(source[key], key)
        result["tags"] = [field_at(value, f"tags.{index}") for index, value in enumerate(source["tags"])]
        result["sections"] = [{key: field_at(value, f"sections.{index}.{key}") for key, value in section.items()} for index, section in enumerate(source["sections"])]
        # Check every field before downgrading any copy-quality warning, so an
        # earlier warning cannot conceal a later empty body or missing field.
        validate_projection_structure(source, result)
        if not self.quality_fallback:
            try:
                validate_projection(source, result, language)
            except ValidationError as error:
                if not quality_warning(error):
                    raise
                self.quality_fallback = True
            else:
                self.cache.put("projection", source, language, source_hash, result)
        return result


def article_document(source, edition):
    """Build the exact structured document consumed by the site's article template."""
    validate_projection_structure(source, edition)
    return {
        "title": edition["title"], "summary": edition["summary"],
        "author": edition["author"], "tags": list(edition["tags"]),
        "sections": [{key: section[key] for key in ("heading", "text", "takeaway") if key in section}
                     for section in edition["sections"]],
    }


class SiteClient:
    def __init__(self, client):
        self.client = client

    def commit(self, job, translation, *, quality_fallback=False, quality_attempts=0):
        translation = article_document(job["projection"], translation)
        body = {"id": job["id"], "sourceHash": job["sourceHash"], "translation": translation, "provider": PROVIDER}
        if quality_fallback:
            body.update({"qualityFallback": True, "qualityAttempts": quality_attempts})
        try:
            result = self.client.send("document", body)
        except urllib.error.HTTPError as error:
            reason = site_rejection(error)
            if reason:
                raise reason from None
            raise
        if not isinstance(result, dict) or result.get("status") not in ("complete", "already_complete") or result.get("id") != job["id"]:
            raise ValidationError("translation_commit_not_confirmed")
        return result


def process_jobs(jobs, translator, client, receipts, deadline):
    results = []
    for job in jobs:
        entry = {"id": job["id"], "language": job["language"], "sourceHash": job["sourceHash"]}
        if time.monotonic() >= deadline:
            entry["status"] = "deferred_budget"
        else:
            try:
                translation = translator.translate(job)
                quality_fallback = translator.quality_fallback
                try:
                    if quality_fallback:
                        client.commit(job, translation, quality_fallback=True, quality_attempts=QUALITY_ATTEMPTS)
                    else:
                        client.commit(job, translation)
                except ValidationError as error:
                    # The site may apply a stricter numeric/script check than
                    # the local runner. Treat that server rejection as the
                    # final bounded quality check, then publish the same
                    # best-effort projection with an auditable receipt.
                    if quality_fallback or not str(error).startswith("server:"):
                        raise
                    client.commit(job, translation, quality_fallback=True, quality_attempts=QUALITY_ATTEMPTS)
                    quality_fallback = True
                entry.update(status="complete", provider=PROVIDER, translationHash=digest(translation), **({"qualityFallback": True, "qualityAttempts": QUALITY_ATTEMPTS} if quality_fallback else {}))
            except BudgetExpired as error:
                entry.update(status="deferred_budget", **safe_error(error))
            except Exception as error:
                entry.update(status="failed", **safe_error(error))
        results.append(entry)
        atomic_json(Path(receipts) / (digest([job["id"], job["sourceHash"]]) + ".json"), entry)
    return results
