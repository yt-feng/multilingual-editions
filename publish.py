"""Generate a bounded edition for a headless site with an HTTPS publishing API."""
import gzip
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

import translation as tr


ROOT = Path(".edition")
WEIGHTS = Path(".models")
MAX_PACK = 10 * 1024 * 1024
PUBLISH_PATHS = {"ready", "queue", "document", "receipts", "publish", "checkpoint",
                 "covers", "claim", "upload", "cover-receipts"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, origin, token, run):
        if not re.fullmatch(r"https://[a-z0-9][a-z0-9.-]*[a-z0-9]", origin):
            raise ValueError("HTTPS origin required")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{32,256}", token) or not re.fullmatch(r"[0-9]{1,24}", run):
            raise ValueError("missing or invalid publishing credential")
        self.origin = origin
        self.headers = {"Authorization": "Bearer " + token, "X-Edition-Run": run, "User-Agent": tr.USER_AGENT}
        self.opener = urllib.request.build_opener(NoRedirect)

    def request(self, path, body=None, content_type="application/json"):
        if path not in PUBLISH_PATHS and not re.fullmatch("asset/[0-9a-f]{64}", path):
            raise ValueError("invalid operation")
        if body is not None and len(body) > MAX_PACK:
            raise ValueError("request too large")
        headers = dict(self.headers, **{"Content-Type": content_type})
        req = urllib.request.Request(self.origin + "/v1/" + path, data=body, headers=headers)
        # No fresh release on an ambiguous publication response.
        attempts = 1 if path == "publish" else 3
        for attempt in range(attempts):
            try:
                with self.opener.open(req, timeout=850 if path == "publish" else 125) as response:
                    data = response.read(MAX_PACK + 1)
                    if len(data) > MAX_PACK:
                        raise ValueError("response too large")
                    return data
            except urllib.error.HTTPError as error:
                if error.code not in tr.RETRY_HTTP or attempt + 1 == attempts:
                    raise
            except (OSError, TimeoutError):
                if attempt + 1 == attempts:
                    raise
            time.sleep(2 ** (attempt + 1))

    def send(self, path, body=None):
        payload = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        return json.loads(self.request(path, payload))


def queue(client, root=ROOT):
    batch = client.send("queue", {})
    jobs = batch["jobs"]
    if not isinstance(jobs, list) or len(jobs) > 24:
        raise ValueError("invalid edition size")
    tr.configure(batch["terms"])
    for job in jobs:
        tr.valid_job(job)
    if len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("duplicate document")
    if jobs:
        tr.atomic_json(root / "batch.json", batch)
    return bool(jobs)


def unpack(raw, folder):
    """Restore validated JSON only. Never load executable state or accept paths."""
    if not raw:
        return
    if len(raw) > MAX_PACK:
        raise ValueError("checkpoint too large")
    limit = tr.MAX_RESULT_BYTES + 8 * 1024 * 1024
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        decoded = stream.read(limit + 1)
    if len(decoded) > limit:
        raise ValueError("expanded checkpoint too large")
    files = json.loads(decoded)
    if not isinstance(files, dict) or len(files) > 50000:
        raise ValueError("invalid checkpoint")
    total = 0
    for key, item in files.items():
        if not re.fullmatch("[0-9a-f]{64}\\.json", key) or not isinstance(item, dict) or set(item) != {"translation"}:
            raise ValueError("invalid checkpoint entry")
        total += len(json.dumps(item, ensure_ascii=False).encode())
        if total > tr.MAX_RESULT_BYTES:
            raise ValueError("checkpoint budget")
        tr.atomic_json(folder / key, item)


def pack(folder):
    files = {}
    items = sorted(folder.glob("*.json"), key=lambda entry: entry.stat().st_mtime, reverse=True)
    total = 0
    for file in items[:50000]:
        if file.is_symlink() or not re.fullmatch("[0-9a-f]{64}\\.json", file.name):
            raise ValueError("invalid result path")
        value = json.loads(file.read_bytes())
        total += len(json.dumps(value, ensure_ascii=False).encode())
        if total > tr.MAX_RESULT_BYTES:
            break
        files[file.name] = value
    while True:
        raw = gzip.compress(json.dumps(dict(reversed(list(files.items()))), ensure_ascii=False).encode(), compresslevel=3)
        if len(raw) <= MAX_PACK:
            return raw
        # Evict the oldest quarter if the compressed transfer budget is tighter.
        files = dict(list(files.items())[:len(files) * 3 // 4])


def translate(client, root=ROOT):
    deadline = time.monotonic() + 1200
    batch = json.loads((root / "batch.json").read_bytes())
    tr.configure(batch["terms"])
    jobs = [tr.valid_job(job) for job in batch["jobs"]]
    if not 0 < len(jobs) <= 24:
        raise ValueError("invalid document count")
    folder = root / "results"
    cache = tr.TranslationCache(folder)
    try:
        unpack(client.request("checkpoint"), folder)
    except Exception:
        print("::warning::No usable checkpoint. Building documents from source.")
    engine = tr.LocalModels(WEIGHTS, deadline)
    translator = tr.ProjectionTranslator(engine, cache)
    results = tr.process_jobs(jobs, translator, tr.SiteClient(client), root / "receipts", deadline)
    cache.prune()
    try:
        ack = json.loads(client.request("checkpoint", pack(folder), "application/octet-stream"))
        if ack.get("stored") is not True:
            raise ValueError("checkpoint unavailable")
    except Exception:
        print("::warning::Could not save incremental translation results.")
    if client.send("receipts", {"results": results}).get("stored") is not True:
        raise ValueError("receipt persistence failed")
    if any(r.get("qualityFallback") for r in results):
        print("::warning::Review the quality notes in the private site receipts.")
    if any(r.get("status") != "complete" for r in results):
        print("::warning::One or more article documents remain unfinished.")


def process(command, client):
    if command == "check":
        if client.send("ready") != {"ready": True, "modelBudget": tr.MAX_MODEL_BYTES}:
            raise ValueError("publisher is unavailable")
        print("Read-only publishing checks passed.")
    elif command == "queue":
        pending = queue(client)
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.write("pending=" + str(pending).lower() + "\n")
    elif command == "translate":
        translate(client)
    elif command == "publish":
        result = client.send("publish", {})
        if result.get("partial") is True:
            print("::warning::Publication is incomplete. Check the private edition report.")
        elif result.get("partial") is not False:
            raise ValueError("no publication receipt")
        else:
            print("Edition publication checks passed.")
    elif command == "covers":
        from covers import release
        release(client)
    else:
        raise ValueError("unknown operation")


if __name__ == "__main__":
    try:
        client = Client(os.environ["EDITION_ORIGIN"], os.environ["EDITION_TOKEN"], os.environ["GITHUB_RUN_ID"])
        process(sys.argv[1], client)
    except Exception:
        print("::error::Edition step failed. Check the protected publisher and site receipts.")
        sys.exit(1)
