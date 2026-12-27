# Multilingual editions

Build structured articles in English and Arabic from Chinese source text.
The generator keeps the title, summary, byline, tags, headings, paragraphs
and optional takeaway fields aligned across editions. It checks quantities,
translated scripts, required terminology and section structure.

## Try the generator

Use Python 3.11 on Linux. Run the offline unit tests with
`python -B -m unittest -v test_documents`. The integration test downloads
the pinned models, converts them to int8 and translates synthetic text.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B smoke.py
```

The translation pipeline uses CPU inference and an English pivot for Arabic.
The integration test checks each document against its source. Local conversion
requires temporary disk space in addition to the 1 GiB converted model budget.
Translation results are kept separately from the reusable model weights.

## Models

The University of Helsinki Language Technology Research Group produced
[OPUS-MT zh-en](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en)
under CC BY 4.0 and
[OPUS-MT en-ar](https://huggingface.co/Helsinki-NLP/opus-mt-en-ar)
under Apache 2.0. The generator changes the weight representation to
CTranslate2 int8 and retains the original model cards. See translation.py for
the exact revisions. No remote model code is enabled.

## Site publishing

This project builds JSON article documents and responsive WebP images for
headless sites. Push and manual runs use synthetic articles and synthetic
pixels. If configured, these runs also make a read-only readiness check.
Only a scheduled execution can publish a live edition. For a standalone test
of the image processor, install `Pillow>=11,<13` and run
`python -B image_smoke.py`.

The optional publisher uses `EDITION_ORIGIN` (an HTTPS site API origin)
and `EDITION_TOKEN` (a credential limited to one site). Its API uses a
bearer token and the same numeric `X-Edition-Run` throughout a release.

| Path under `/v1/` | Purpose |
| --- | --- |
| GET ready | Confirm the destination and model budget |
| POST queue | Reserve up to 24 article projections and literal terminology |
| GET or POST checkpoint | Retrieve or store a bounded gzip bundle of JSON translation results |
| POST document | Submit a structured article edition with its source identity and model revisions |
| POST receipts | Record document outcomes and quality notes |
| POST publish | Finalize available editions and request a live verification receipt |
| POST covers | Read published article metadata and approved fallback artwork descriptors |
| POST claim | Reserve one illustration for a published article |
| GET asset/{digest} | Fetch that article's approved fallback artwork |
| POST upload | Send the 600, 1200 and 2048 pixel WebP files with provenance |
| POST cover-receipts | Record the status of each illustration |

The destination must enforce publication windows, identity, idempotency and
schema checks. Documents use the same structure as `test_documents.py`.
See `test_release.py` and `image_smoke.py` for small in-memory examples.
The generator limits translation to 20 minutes, preserves incremental results
separately from the public model cache, and flags quality exceptions for
review. A structured document always needs its fields and paragraphs intact.
Source material and release receipts stay out of Actions artifacts and logs.

The image processor can send **published** article titles, summaries and art
direction to Pollinations for anonymous illustration. After the first failed
request, it uses approved artwork from the site for the rest of that edition.
The destination must provide only material authorized for this use.
