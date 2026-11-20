# Weights

| File | Size | SHA-256 |
|---|---|---|
| `aksara-jawa-ocr-fase9_ctrl.pt` | 17.6 MiB | `4aea42c5f8507b759f5543f52cd1c1240533f914818176e05fc6fa172a6e566a` |

The official recognizer of the paper (`fase9_ctrl`): a CRNN with CTC for one printed line of Javanese script, trained on
synthetic lines only. License: CC BY-NC 4.0 (`LICENSE`). Model card with training data, results and limits:
[`docs/MODEL_CARD.md`](../docs/MODEL_CARD.md).

```bash
sha256sum -c weights/SHA256SUMS
python -m src.infer weights/aksara-jawa-ocr-fase9_ctrl.pt line.png
```

The file holds the weights, the model configuration, the tokenizer and the training arguments. It is the official training
checkpoint without optimizer and scheduler state, so the weights are identical. It was written by `scripts/release_weights.py`.
