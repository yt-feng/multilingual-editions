"""Offline tests with an in-memory article service."""
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import urllib.error

import covers
import publish as pub
from test_documents import job, Engine


def terms():
    return {"glossary": {"zh-en": [], "en-ar": []}, "rules": {"en": [], "ar": []},
            "forbidden": {"en": [], "ar": []}, "reviewed": {}}


class Publisher:
    def __init__(self):
        self.jobs = [job("en"), job("ar")]
        self.documents = []
        self.results = []
        self.buffer = b""

    def send(self, operation, body):
        if operation == "queue":
            return {"jobs": self.jobs, "terms": terms()}
        if operation == "receipts":
            self.results = body["results"]
            return {"stored": True}
        if operation != "document":
            raise ValueError("unknown operation")
        self.documents.append(body)
        return {"status": "complete", "id": body["id"]}

    def request(self, operation, body=None, content_type=None):
        if operation != "checkpoint":
            raise ValueError("unexpected path")
        if not body:
            return self.buffer
        self.buffer = body
        return b'{"stored":true}'


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.site = Publisher()

    def test_generate_and_restore_staged_editions(self):
        with patch.object(pub.tr, "LocalModels", return_value=Engine()) as mock:
            for index in (0, 1):
                path = self.root / str(index)
                self.assertTrue(pub.queue(self.site, path))
                pub.translate(self.site, path)
                self.assertEqual([r["status"] for r in self.site.results], ["complete", "complete"])
                self.assertEqual(len(self.site.documents), (index + 1) * 2)
                self.assertTrue(mock.return_value.calls if not index else not mock.return_value.calls)
                mock.return_value.calls.clear()

    def test_preflight_without_work_does_not_install_models(self):
        with patch.object(pub.tr, "LocalModels") as mock:
            self.site.jobs = []
            self.assertFalse(pub.queue(self.site, self.root))
            self.assertFalse((self.root / "batch.json").exists())
            mock.assert_not_called()

    def test_document_identity(self):
        client = Mock()
        client.send.return_value = {"id": "unknown", "status": "complete"}
        with self.assertRaises(pub.tr.ValidationError):
            pub.tr.SiteClient(client).commit(job(), job()["projection"])
        client.send.return_value = {"id": job()["id"], "status": "already_complete"}
        pub.tr.SiteClient(client).commit(job(), job()["projection"])

    def test_pack_paths(self):
        with self.assertRaises(ValueError):
            pub.unpack(gzip.compress(b'{"../escape.json":{"translation":"invalid"}}'), self.root)
        self.assertFalse(list(self.root.iterdir()))

    def test_invalid_batches(self):
        for jobs in ([job()] * 25, [job(), job()], [dict(job(), sourceHash="invalid")]):
            self.site.jobs = jobs
            with self.assertRaises(ValueError):
                pub.queue(self.site, self.root)

    def test_https_only(self):
        for url in ("https://example.org/path", "https://user@example.org", "http://example.org"):
            with self.assertRaises(ValueError):
                pub.Client(url, "D" * 48, "1")
        client = pub.Client("https://example.org", "D" * 48, "1")
        with self.assertRaises(ValueError):
            client.send("../run", {})
        self.assertIsNone(pub.NoRedirect().redirect_request(None))

    def test_bounded_retries(self):
        client = pub.Client("https://example.org", "D" * 48, "1")
        for path, code, attempts in (("document", 503, 3), ("publish", 503, 1), ("claim", 409, 1)):
            failure = urllib.error.HTTPError("https://example.org", code, "unavailable", {}, io.BytesIO())
            self.addCleanup(failure.close)
            with patch.object(client.opener, "open", side_effect=failure) as request, patch("time.sleep"):
                with self.assertRaises(urllib.error.HTTPError):
                    client.send(path, {})
                self.assertEqual(request.call_count, attempts)

    def test_illustration_fallback_once(self):
        site = Mock()
        renderer = covers.Renderer(site)
        with patch.object(covers, "anonymous_image", side_effect=OSError) as call, patch.object(covers, "from_library") as library:
            for _ in range(2):
                renderer.render("a" * 64, "synthetic", {})
            self.assertEqual(library.call_count, 2)
            self.assertEqual(call.call_count, 1)

    def test_already_published_cover(self):
        site = Mock()
        site.send.return_value = {"status": "complete"}
        with patch.object(covers, "anonymous_image") as provider:
            covers.Renderer(site).one({"key": "a" * 64, "slug": "example", "prompt": "example"})
            provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
