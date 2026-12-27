import copy
import unittest
import tempfile
import time
import json
from pathlib import Path
import translation as tr

SOURCE = {"title": "花园", "summary": "花园里有3朵花。", "author": "", "tags": ["春天"],
          "sections": [{"heading": "天气", "text": "花园里有3朵花。\n\n今天天气好。", "takeaway": "春天"}]}
EN = {"花园": "Garden", "花园里有3朵花。": "There are 3 flowers in the garden.", "春天": "Spring",
      "天气": "Weather", "今天天气好。": "The weather is good today."}
AR = {"Garden": "حديقة", "There are 3 flowers in the garden.": "هناك ٣ زهور في الحديقة.",
      "Spring": "الربيع", "Weather": "الطقس", "The weather is good today.": "الطقس جميل اليوم."}


class Engine:
    def __init__(self):
        self.calls = []

    def token_count(self, text, pair):
        return len(text)

    def translate(self, text, pair, attempt=0):
        self.calls.append((text, pair, attempt))
        return (EN if pair == "zh-en" else AR)[text]

    def check_budget(self):
        pass


def job(language="en"):
    return dict(id="sample-" + language, projection=copy.deepcopy(SOURCE),
                sourceHash=tr.digest(SOURCE), language=language)


class Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.engine = Engine()
        self.translator = tr.ProjectionTranslator(self.engine, tr.TranslationCache(self.root / "results"))

    def test_whole_document_and_cache(self):
        for lang in ("en", "ar"):
            result = self.translator.translate(job(lang))
            tr.validate_projection(SOURCE, result, lang)
            self.assertFalse(self.translator.quality_fallback)
            self.assertEqual(result, tr.article_document(SOURCE, result))
            self.assertIn("3", result["summary"])
            calls = len(self.engine.calls)
            self.assertEqual(result, self.translator.translate(job(lang)))
            self.assertEqual(calls, len(self.engine.calls))

    def test_malformed_document(self):
        for invalid in (dict(SOURCE, sections=[]), dict(SOURCE, author="new"), dict(SOURCE, tags=[]),
                        dict(SOURCE, sections=[dict(SOURCE["sections"][0], text="")])):
            with self.assertRaises(tr.ValidationError):
                tr.article_document(SOURCE, invalid)

    def test_identity_and_number_checks(self):
        tr.validate_field("数量为2亿。", "A total of 200 million.", "en")
        for bad in ("200 billion", "200 million percent 42%", "2亿"):
            with self.assertRaises(tr.ValidationError):
                tr.validate_field("数量为2亿。", bad, "en")
        with self.assertRaises(tr.ValidationError):
            tr.valid_job(dict(job(), sourceHash="none"))

    def test_budget_and_confirmation(self):
        item = job()
        class Store:
            def send(self, endpoint, body):
                return {"id": body["id"], "status": "already_complete"}
        client = tr.SiteClient(Store())
        state = tr.process_jobs([item], self.translator, client, self.root / "log", 0)
        self.assertEqual(state[0]["status"], "deferred_budget")
        state = tr.process_jobs([item], self.translator, client, self.root / "log", time.monotonic() + 5)
        self.assertEqual(state[0]["status"], "complete")

    def test_two_attempts_then_structural_checks(self):
        self.engine.translate = lambda text, pair, attempt: "Missing words"
        result = self.translator.translate(job())
        self.assertTrue(self.translator.quality_fallback)
        tr.validate_projection_structure(SOURCE, result)

    def test_numeric_markers(self):
        protected, restore = tr.protect_numbers("3% and 20%", "zh-en")
        self.assertEqual(restore(protected), "3% and 20%")
        with self.assertRaises(tr.ValidationError):
            restore("lost number")

    def test_terminology_is_literal(self):
        terms = dict(glossary={"zh-en": [[".x", "Example", False]], "en-ar": []},
                     rules={"en": [], "ar": []}, forbidden={"en": [], "ar": []}, reviewed={})
        tr.configure(terms)
        tr.configure(terms)
        self.assertEqual(tr.protect_glossary("ax .x", "zh-en")[0], "ax Example")


if __name__ == "__main__":
    unittest.main()
