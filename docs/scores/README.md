# Line scores on NusaAksara

`nusaaksara_line_scores.tsv` holds one row per model and line of the Javanese part of NusaAksara (745 lines): the image
name, the page, our page class (`cetak` = printed, `tulisan tangan` = handwritten), the length of the label, the length of
the model output, the edit distance between them, and the same two figures with spaces removed. It carries numbers only.
The label text and the model output are not included, because the NusaAksara licence does not allow the labels to be
redistributed and the outputs are close to them.

With this file the character error rates, the page-bootstrap confidence intervals and the paired permutation tests of the
paper on NusaAksara can be recomputed: sum `edits` and `ref_len` over lines (or over the lines of one class), and resample
or permute by `page`. The official model is `fase9_ctrl` (12.34% on the printed lines, 20.31% on all lines);
`fase9_ctrl_beam` is the same model with beam search and the language model. `rep_*`, `attn_*` and `kraken*` are the
three-seed arms, `ft_s*` the fine-tuned seeds and `ftctrl_s*` their controls.

Written by `scripts/release_predictions.py`, which also checks that the file reproduces the two official figures.
