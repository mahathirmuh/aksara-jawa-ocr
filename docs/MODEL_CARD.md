# Model card: aksara-jawa-ocr `fase9_ctrl` (CRNN-CTC, printed Javanese script lines)

Status: **prepared, not yet published**. Publishing the weights is a decision of the authors (the repository is private at the
time of writing, and the extra training fonts have no stated license, see "Licenses").

## Files

| File | Size | SHA-256 |
|---|---|---|
| `fase9_ctrl/last_snapshot.pt` | 53M | `27c4d4d94a44f1720cd7a259e212f4d6ff7679f127bc284805baeceea518e656` |

The checkpoint is a PyTorch `torch.save` dictionary with keys `model` (state dict), `model_config`, `args` (training arguments),
`step`, `tokenizer` (character set and visual-order table) and `best_cer`. Load it with `src.infer.load_checkpoint`:

```bash
python -m src.infer out/checkpoints/fase9_ctrl/last_snapshot.pt line.png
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
| Kajawen (1927-1928 magazine), lines kept by the label aligner, spaces ignored | 1,859 | 8.50% |

The NusaAksara lines were read at least 85 times during development, so those figures are optimistic. The Kajawen labels come from
unproofread Wikisource transcriptions split by an aligner. No reader of Javanese script has audited the labels or the page classes.

## Intended use and limits

- Input: one printed text line of Javanese script, cropped tightly, dark ink on a light background, any resolution (the image is
  scaled to a height of 96 pixels). Pages must be segmented into lines by another tool, which is outside this repository.
- Not for handwriting, palm-leaf manuscripts, or lines in other scripts. Latin letters and Arabic digits in the image are not read.
- The model emits few word spaces, because most real Javanese print has none, and it reads only three of the 44 rare characters.

## Licenses

- Code: see the repository license. Weights: to be decided by the authors before publication.
- The weights were trained on renderings of Noto Sans Javanese (OFL), Tuladha Jejeg OT (OFL) and seven fonts from the Aksara di
  Nusantara catalog whose licenses are not stated; the catalog fonts are not redistributed, and their SHA-256 hashes are in
  `fonts/extra/SOURCES.md`. NusaAksara (non-commercial license) was used for evaluation only.

## Citation

Nareswari, D. I., Muhammad, M., Sunaryono, D., Amaliah, B. "Visual-Order CRNN-CTC Recognition and Rule-Based Transliteration for
Printed Javanese Script Lines Using Synthetic Training Data" (manuscript, 2026). Repository: https://github.com/mahathirmuh/aksara-jawa-ocr
