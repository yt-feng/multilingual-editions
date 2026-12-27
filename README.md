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
