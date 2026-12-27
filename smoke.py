"""Produce and check two article documents from a synthetic source."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from translation import (LocalModels, MAX_MODEL_BYTES, ProjectionTranslator,
                         TranslationCache, article_document, digest, validate_projection)


def model_test():
    source = {
        "title": "今天是个好日子。", "summary": "今天阳光明媚。",
        "author": "", "tags": [],
        "sections": [{"heading": "春天来了。", "text": "孩子们在公园里玩耍。"}],
    }
    models = Path(".models")
    with TemporaryDirectory() as scratch:
        engine = LocalModels(models, time.monotonic() + 1200)
        translator = ProjectionTranslator(engine, TranslationCache(scratch))
        for lang in ("en", "ar"):
            result = translator.translate(dict(projection=source, sourceHash=digest(source), language=lang))
            document = article_document(source, result)
            validate_projection(source, document, lang)
            print("Verified generated document", lang)
    size = sum(item.stat().st_size for item in models.rglob("*") if item.is_file())
    if not 0 < size <= MAX_MODEL_BYTES:
        raise ValueError("unexpected model footprint")
    print("Converted model bytes", size)


if __name__ == "__main__":
    model_test()
