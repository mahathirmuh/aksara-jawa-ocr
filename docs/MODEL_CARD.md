# Model card: aksara-jawa-ocr `fase9_ctrl` (CRNN-CTC, printed Javanese script lines)

Status: **released in this repository on 2026-11-20** (folder `weights/`) under CC BY-NC 4.0. Seven of the nine training fonts
have no stated license, see "Licenses".

## Files

| File | Size | SHA-256 |
|---|---|---|
| `weights/aksara-jawa-ocr-fase9_ctrl.pt` | 17.6 MiB | `4aea42c5f8507b759f5543f52cd1c1240533f914818176e05fc6fa172a6e566a` |

The file is a PyTorch `torch.save` dictionary with keys `model` (state dict), `model_config`, `args` (training arguments),
`step`, `tokenizer` (character set and visual-order table) and `best_cer`. It is the official training checkpoint
(`fase9_ctrl/last_snapshot.pt`, 53 MiB, SHA-256 `27c4d4d94a44f1720cd7a259e212f4d6ff7679f127bc284805baeceea518e656`) without the
optimizer and scheduler state, written by `scripts/release_weights.py`, which checks that every weight tensor is identical.
Load it with `src.infer.load_checkpoint`:

```bash
sha256sum -c weights/SHA256SUMS
python -m src.infer weights/aksara-jawa-ocr-fase9_ctrl.pt line.png
```

## Model

- Architecture: CRNN. Seven convolutional layers with batch normalization (input height 96 pixels, width stride 4), linear projection
  to 256 features, two BiLSTM layers with 256 units per direction, linear output layer with 93 classes including the CTC blank.
  4,590,909 parameters.
- Targets: visual order (pre-base signs taling U+A9BA and dirga mure U+A9BB moved before their base letter), restored to Unicode
  logical order at decoding. Output is NFC Unicode in the Javanese block U+A980 to U+A9DF plus space.
- Decoding: greedy (official figures). Optional prefix beam search (width 16) with a character 5-gram language model
  (`data/charlm/o5_n300000_ds0.5_std0.5.pkl`, alpha 0.25, beta 0.5), not included in this file.
- Training: 9,298 steps in seven stages, 297,504 samples from 64,595 distinct corpus lines, AdamW, one-cycle schedule, batch 32,
  on an Intel integrated GPU (PyTorch XPU) and reproduced bit-for-bit on an NVIDIA GPU with 32-bit kernels.

## Training data

Synthetic only. Lines of Javanese Wikipedia (snapshot 20231101) transliterated into Javanese script by a rule-based tool, rendered
with nine fonts (Noto Sans Javanese, Tuladha Jejeg OT and seven fonts from the Aksara di Nusantara catalog) through Pillow with the
Raqm layout engine, with space removal, syllable spacing, standard spelling and twelve degradations applied at random. No real
image was used for training. Rare characters (capital-style consonants, aspirated consonants, independent vowels, rare punctuation)
occur in about 100 training lines each and are mostly not read by this model.

## Evaluation (see the paper for details)

| Set | Lines | CER |
|---|---|---|
| G1, synthetic clean, held-out font Javanese Text | 10,000 | 0.23% |
| G2, synthetic with eight degradations | 10,000 | 0.72% |
| G3, NusaAksara, all real lines | 745 | 20.31% |
| NusaAksara, printed lines only | 308 | 12.34% |
| NusaAksara, handwritten lines (out of scope) | 437 | 27.96% |
| Kajawen (1927-1928 magazine), development lines kept by the label aligner, spaces ignored | 1,859 | 8.50% |
| Kajawen, fresh test lines (read once; new pages of the 22 issues of the development set; the 66.6% of the crops that the label aligner kept), spaces ignored | 1,758 | 8.59% |
| Kajawen, gold subset: 122 lines drawn before the aligner filters and labeled by one reader (88 kept lines 7.98%, 34 removed lines 13.54%) | 122 | 9.49% |
| Kajawen, fresh pages scored without the aligner (all 2,639 crops of 44 pages against the page transcription; also counts headings and captions) | 44 pages | 19.48% |

The NusaAksara lines were read at least 91 times during development, so those figures are optimistic. The Kajawen labels come from
unproofread Wikisource transcriptions split by an aligner. One reader of Javanese script, who is not an author, audited a sample of 298 Kajawen labels
(four faulty, nine undecided) and sorted the 92 NusaAksara pages blind (89 decided, each as in the split above).

## Intended use and limits

- Input: one printed text line of Javanese script, cropped tightly, dark ink on a light background, any resolution (the image is
  scaled to a height of 96 pixels). Pages must be segmented into lines by another tool, which is outside this repository.
- Not for handwriting, palm-leaf manuscripts, or lines in other scripts. Latin letters and Arabic digits in the image are not read.
- The model emits few word spaces, because most real Javanese print has none, and it reads only three of the 44 rare characters.

## Licenses

- Code: see the repository license. Weights: CC BY-NC 4.0 (`weights/LICENSE`). The non-commercial terms were chosen because the
  license status of seven training fonts is open and because the evaluation data are non-commercial.
- The weights were trained on renderings of Noto Sans Javanese (OFL), Tuladha Jejeg OT (OFL) and seven fonts from the Aksara di
  Nusantara catalog whose licenses are not stated; the catalog fonts are not redistributed, and their SHA-256 hashes are in
  `fonts/extra/SOURCES.md`. NusaAksara (non-commercial license) was used for evaluation only.

## Citation

Nareswari, D. I., Muhammad, M., Sunaryono, D., Amaliah, B., Firgiawan, W. "Visual-Order CRNN-CTC Recognition and Rule-Based Transliteration for
Printed Javanese Script Lines Using Synthetic Training Data" (manuscript, 2026). Repository: https://github.com/mahathirmuh/aksara-jawa-ocr
