# Training data sources

This project ships no pretrained weights and no bundled dataset (see the
main README for why). `isl ingest` trains from images and videos you supply,
one folder per sign. That works equally well on your own webcam recordings
(`isl enroll` is the guided path for that) or on a public dataset reorganised
into the same layout.

## Public ISL datasets worth knowing about

**Static fingerspelling and digits** — feed these to the static head via
`ingest`:

- **Indian Sign Language (ISL), character level** — Kaggle, user
  `prathumarikeri`. Covers A–Z and 1–9 (ISL's "0" matches ASL's, so it's
  omitted), compiled from several smaller sources. A reasonable first
  dataset to try the pipeline on.
  https://www.kaggle.com/datasets/prathumarikeri/indian-sign-language-isl

- **Indian Sign Language** — IEEE DataPort. Roughly 14,000 high-resolution
  images across A–Z and 1–9 (about 400 per class), captured from three
  signers for some variation in hand shape and skin tone.
  https://ieee-dataport.org/keywords/indian-sign-language

**Word-level signs** — these are videos, so they feed the dynamic head:

- **INCLUDE** (AI4Bharat / IIIT). 4,287 videos across 263 word signs in 15
  categories, recorded by experienced signers; a 50-word `INCLUDE-50`
  subset exists for faster experiments.
  https://dl.acm.org/doi/10.1145/3394171.3413528

- **ISL-CSLTR** — Mendeley Data. Sentence-level: 700 annotated videos over
  about 100 spoken-language sentences from 7 signers, plus word-level frame
  crops.
  https://data.mendeley.com/datasets/kcmpdxky7p/1

None of these are bundled here — check each dataset's own license before
using it, and especially before redistributing a model trained on it (see
the note in [LICENSE](../LICENSE)).

## Reorganising a downloaded dataset for `ingest`

`ingest` expects:

```
data/raw/
  A/        img001.jpg  img002.jpg  ...
  B/        ...
  HELLO/    take01.mp4  take02.mp4      <- videos train the dynamic head
```

If a dataset instead gives you a CSV of paths and labels, or folders keyed
by signer rather than by sign, a short script that copies or symlinks files
into `data/raw/<label>/` is normally all that's needed. Label names don't
have to match this project's default inventory (`isl labels`) — any folder
name becomes a trainable label, custom signs included. Once it's laid out:

```bash
python -m isl ingest data/raw
```

or point it straight at a `.zip` in the same layout — it's extracted
automatically.

## Recording your own instead

For a system you'll actually rely on, your own recordings usually beat an
imported dataset: they match your hand size, skin tone, camera and lighting,
which are exactly the things that make a hand-pose classifier brittle across
signers. `isl enroll` walks through the alphabet, digits, and any word list
you give it, one sign at a time, with a countdown and the relevant ISL hint
on screen — 10–15 minutes gets you a usable model.

Mixing both is fine: `enroll` and `ingest` both *add* samples to the same
store unless you pass `--replace`, so importing a public dataset first and
then recording your own on top of it (or vice versa) works without extra
steps.
