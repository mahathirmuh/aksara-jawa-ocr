# Kajawen lines: a printed Javanese-script line test set

1,859 line images of printed Javanese script (*aksara Jawa*) with Unicode labels, cut from 44 pages of the Javanese
magazine *Kajawen* (1927–1928, 22 issues). This folder is part of the repository of the paper *Printed Javanese Script
Recognition with a CRNN–CTC Model Trained Entirely on Synthetic Line Images*
(<https://github.com/mahathirmuh/aksara-jawa-ocr>), and the set was built as its fresh test set. Every model in the paper
read it once, after development had ended.

## Contents

| Path | What it is |
|---|---|
| `data/images/` | all 2,670 line crops of the 44 pages (PNG, grey, tight ink boxes) |
| `data/labels.tsv` | the test set: 1,859 crops with their labels (`image_path`, `text`, `source_id`) |
| `data/labels_all.tsv` | every labelled crop with its `status` (`kept` = test set) |
| `data/lines.jsonl` | every crop: page, column, line index, ink box, status, aligner reading, label |
| `data/manifest.json` | page sources (Commons file, SHA-1, Wikisource revision), scan resolution, filter rules and counts |
| `data/alt/` | labels from two alternative aligners (sensitivity analysis of the paper): `labels_noscan.tsv` (1,548 lines), `labels_nofonts.tsv` (1,521 lines), with `labels_all_*.tsv` and `manifest_*.json` |

Image paths in all TSV files are relative to `data/`.
| `source/` | the Wikisource transcriptions (`wikitext.json`, with revision ids), the page selection and render metadata |
| `code/` | page selection, page rendering, line segmentation and label alignment |
| `predictions/` | the reading of every crop by every model of the paper, one TSV per model (see "Model predictions") |

## Development set and fresh test set (November 2026)

After every model of the paper had read the 1,859 lines above, they became a **development set** and a second, **fresh test
set** was drawn. Use the fresh set for final results and the first set for development.

| Path | What it is |
|---|---|
| `data/fresh/labels.tsv` | the fresh test set: 1,758 lines (62,426 characters) from 44 further pages, two per issue (42 pages kept at least one line) |
| `data/fresh/images/`, `labels_all.tsv`, `lines.jsonl`, `manifest.json` | as for the first set: all 2,639 line crops of the 44 pages, every labelled crop with its status, every crop with its position |
| `data/ft_train.tsv` | 1,199 development lines from 15 randomly chosen issues, used for fine-tuning in the paper |
| `data/ft_val.tsv` | 660 development lines from the other seven issues, used to pick the fine-tuned checkpoint |
| `source/selection_fresh.json` | the fresh page selection (same rule, seed 1, pages of the first set excluded) |

The fresh pages were selected, rendered, cut and labeled with the same code, the same aligner and the same filters as the first
set. Each final model of the paper read the fresh set once. Both sets share the same caveats: the transcriptions are mostly not
proofread and the line boundaries come from a model. A sample of the labels was audited by one reader (next section).

Scored without the aligner (all 2,639 crops of each of the 44 fresh pages joined and compared with the page transcription, script
characters only), the official model reaches 19.48% (95% CI over issues 15.79-23.46) against 8.59% on the kept lines. Fine-tuning
lowers the page-level figure by 3.23 points against controls (95% CI over issues -3.66 to -2.83), so that gain does not depend on
which lines the aligner kept.

## Model predictions

`predictions/dev/<model>.tsv` and `predictions/fresh/<model>.tsv` hold the greedy reading of every crop (`image`, `prediction`),
in page, column and line order. File names match `data/images/` and `data/fresh/images/`. Every CER, confidence interval and
p-value of the paper on these lines can be recomputed from these files and the label files: remove spaces from the prediction,
sum edits over lines and resample pages or issues. The official model is `fase9_ctrl`. `rep_*`, `attn_*`, `kraken*` are the
three-seed arms, `ft_s*` the fine-tuned seeds and `ftctrl_s*` their controls. Six arms added later (`rep_bare_s*`,
`rep_nodrop_s*`) read only the 1,865 labeled development crops. `scripts/release_predictions.py check` in the repository
recomputes the official figures (8.50% and 8.59%) from the released files alone.

## Label audit (November 2026)

One reader of Javanese script, who is not an author of the paper, compared a stratified random sample of 298 kept labels with their crops: five lines from every
page of the fresh set (210 lines) and two from every page of the development set (88 lines). The sample and the analysis were
fixed before the reader answered.

| Verdict | Lines | Meaning |
|---|---|---|
| `match` | 285 | the label shows what the crop shows |
| `differ` | 4 | the label carries characters that the crop does not show, each time at a line edge (all four in the fresh set) |
| `undecided` | 9 | the reader could not decide, in seven cases because of small slanted type |

Faulty labels make up 1.34% of the sampled lines (95% CI over pages 0.32 to 2.71), or 4.36% if every undecided line counts as
faulty. `data/audit_labels.tsv` lists the 298 lines with their verdict and, for the four faulty lines, the label corrected by
the reader (`corrected_text`). The released labels are unchanged, so results stay comparable with the paper. Limits: one
reader, a sample, and no audit of the crops that the filters removed.

## Gold subset (November 2026)

The kept lines are the ones the aligner could label, so they are easier than the rest. To measure that, 132 crops were drawn at
random from all 2,639 crops of the fresh pages before any filter (seed 2), with the analysis fixed in advance. A second reader
of Javanese script (not the reader of the label audit) saw each crop with the aligner label as a draft and without the filter status,
then accepted the draft or wrote the label. `data/fresh/gold_subset.tsv` lists the 132 crops: `filter_status`, `crop_kind`
(`line`, `cut or merged line`, `not Javanese script`, `illegible`), `label_source` and `gold_text`.

| Group | Gold lines | CER of the official model, spaces removed | Aligner label exactly right |
|---|---|---|---|
| all gold lines | 122 | 9.49% (95% CI over pages 7.55-11.51) | 87.7% |
| kept by the filters | 88 | 7.98% (6.35-9.63) | 96.6% |
| removed by the filters | 34 | 13.54% (8.70-19.26) | 64.7% |

Of the 132 crops, 127 are text lines, four are not Javanese script and one is illegible. Five text lines without a usable draft
stayed unlabeled; all five were removed by the filters, so 13.54% is probably too low. Because the reader saw the drafts, the gold
labels are not independent of them. One reader, 132 crops. Eleven lines are also in the label-audit sample and
both readers accepted the label of each, which is too small an overlap to count as agreement between readers.

## How the set was built

1. **Pages.** From each of 22 issues, two pages were drawn at random (seed 0) among the pages with at least 1,500
   Javanese characters and at most 2% Latin letters or digits in their transcription (`code/kajawen_text.py`). No model
   output was used for the selection.
2. **Images.** The original PDF scans from Wikimedia Commons were rendered at their scan resolution (344–503 ppi)
   (`code/kajawen_pages.py`) and cut into columns and lines by projection profiles, with photographs masked
   (`code/kajawen_segment.py`).
3. **Labels.** Wikisource stores one transcription per page, so the page text was split into line labels by a CRNN–CTC
   *aligner* (`code/kajawen_align.py`) that was trained with the recipe of the paper (seed 4) and never evaluated on this
   set. Its greedy reading of each crop is aligned with the transcription (Levenshtein); runs of at least three
   identically read characters serve as anchors; the line boundaries between anchors are chosen jointly, at valid
   syllable boundaries, by maximising the CTC likelihood of the labels under the aligner.
4. **Filters.** A crop is kept only if its label and the text around both boundaries contain only Javanese-script
   characters, the label has at least five characters and no Javanese digits (the print uses Western digits, which the
   transcribers often replaced), both boundaries are anchored, the crop is at most 1.6 line pitches high and the aligner
   CER is at most 50%. Of 2,670 crops, 1,859 lines (68,832 characters) were kept; 237 had no anchor, 379 lay at an end
   of an anchored chain, 162 contained Latin text in or around the label, 25 contained Javanese digits, 2 were too tall
   and 6 had a high aligner CER.

## Evaluation

The transcriptions separate words only with zero-width spaces, so labels contain no spaces. Use the character error
rate (CER) with spaces removed from the model output, summed over lines, and report confidence intervals that resample
pages. Results of the paper's official model:

| Label set | Aligner recipe | Lines | CER, spaces removed |
|---|---|---|---|
| `data/labels.tsv` (main test set) | full | 1,859 | 8.50% (95% CI 7.41–9.68) |
| `data/alt/labels_noscan.tsv` | without scan-like degradations | 1,548 | 7.31% |
| `data/alt/labels_nofonts.tsv` | without extra fonts | 1,521 | 7.55% |
| lines kept with identical labels in all three | — | 1,237 | 6.32% |
| whole pages, no aligner (all 2,670 crops joined per page vs. the page transcription) | — | 44 pages | 18.49% (95% CI over issues 15.67–21.30) |

Weaker aligners anchor fewer lines, and the lines they keep are easier. The page-level figure needs no aligner but also
counts headings, captions, fragments of illustrations, text the segmentation missed and reading-order differences, so
the CER of all printed lines of these pages probably lies between 8.50% and 18.49%. Pages come in pairs from 22 issues;
resample issues when computing confidence intervals (the line-level interval over issues is 7.14–9.98%).

## Known limitations

- **The transcriptions are volunteer work and mostly not proofread** (449 of the 468 transcribed pages of the magazine
  were marked "not proofread" when retrieved). Label noise raises the CER of every model.
- **Line boundaries come from a model.** The outer two characters of each line carry about twice the error rate of the
  rest, which bounds the cost of misplaced boundaries at about 0.9 CER points for the paper's official model.
- **The filters favour lines that a CRNN of the paper's recipe can anchor**, which may favour similar models. The labels
  in `data/alt/` come from aligners with other recipes; the paper reports how its conclusions change with them.
- **Only a sample of the labels has been audited, by one reader** (298 lines, see "Label audit" above).

## Licence and attribution

- Page scans: public domain (Wikimedia Commons; credit Yayasan Sastra Lestari). The crops in `data/images/` are derived
  from them.
- Transcriptions and the labels derived from them (`source/wikitext.json`, `data/*.tsv`, `data/lines.jsonl`,
  `data/alt/`): CC BY-SA 4.0, from the contributors of the *Kajawen* pages on multilingual Wikisource
  (<https://wikisource.org/wiki/Category:Kajawen>); the revision of each page is listed in `data/manifest.json` and
  `source/wikitext.json`.
- Code in `code/`: see `LICENSE`.

## Running the code

Run the scripts from `kajawen-lines/code/` after copying their inputs next to them (`cp ../source/*.json .`):
`kajawen_text.py select` (page selection), `kajawen_pages.py` (downloads the PDFs from Wikimedia Commons and rasterises
the pages), `kajawen_segment.py all` (line crops) and `kajawen_align.py CHECKPOINT` (labels). Intermediate files (about
1.3 GB of PDFs, page images and crops) are written next to the scripts and ignored by git. The alignment step imports the
recogniser from `src/` of this repository (override with `AKSARA_REPO`) and needs an aligner checkpoint trained with the
replication recipe of `scripts/rep_seeds.py` (full recipe, seed 4); by default it writes to `data/real/kajawen/` of the
repository. The other steps need Python 3.12, Pillow, NumPy and poppler (`pdftoppm`); downloads use the Wikimedia APIs
with an identifying user agent.
