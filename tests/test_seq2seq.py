"""Recogniser attention encoder-decoder (fase 12): bentuk, mask kausal, mask padding, target, dan konversi urutan."""

import torch

from src.seq2seq import PAD, AttnRecognizer, strip, targets
from src.tokenizer import TOKENIZER_PATH, Tokenizer
from src.train_seq2seq import LogicalTargets

N_CHARS = 92


def tiny() -> AttnRecognizer:
    torch.manual_seed(0)
    return AttnRecognizer(N_CHARS, channels=(8, 8, 16, 16), hidden=32, enc_layers=1, dec_layers=1, heads=2, ff=64).eval()


def test_shapes_and_vocab():
    m = tiny()
    x = torch.rand(2, 1, 96, 320)
    tgt_in = torch.tensor([[m.bos, 5, 6, 7], [m.bos, 9, PAD, PAD]])
    logits = m(x, torch.tensor([80, 50]), tgt_in)
    assert logits.shape == (2, 4, N_CHARS + 3)
    assert (m.bos, m.eos, m.vocab) == (N_CHARS + 1, N_CHARS + 2, N_CHARS + 3)


def test_decoder_is_causal():
    m = tiny()
    x = torch.rand(1, 1, 96, 200)
    a = torch.tensor([[m.bos, 5, 6, 7, 8]])
    b = torch.tensor([[m.bos, 5, 6, 40, 41]])
    la, lb = m(x, None, a), m(x, None, b)
    assert torch.allclose(la[:, :3], lb[:, :3], atol=1e-5)   # posisi 0..2 tidak melihat token 3..4
    assert not torch.allclose(la[:, 3:], lb[:, 3:], atol=1e-5)


def test_padding_frames_are_ignored():
    """Isi kolom padding di kanan (di luar medan reseptif CNN ~50 px) tidak boleh mengubah keluaran bila frame padding
    dimask. Kontrolnya: padding nol (seperti collate) lawan padding tinta penuh; dua derau acak terlalu mirip bagi
    jaringan yang belum dilatih untuk menunjukkan apa pun."""
    m = tiny()
    x = torch.zeros(1, 1, 96, 600)
    x[..., :240] = torch.rand(1, 1, 96, 240)         # citra asli 240 px, dipad nol seperti collate
    y = x.clone()
    y[..., 240 + 64:] = 1.0
    frames, tgt = torch.tensor([60]), torch.tensor([[m.bos, 5, 6]])   # frame valid = 240 // 4
    assert torch.allclose(m(x, frames, tgt), m(y, frames, tgt), atol=1e-6)
    assert (m(x, None, tgt) - m(y, None, tgt)).abs().max() > 1e-5     # tanpa mask, padding memang terbaca


def test_targets_and_strip():
    tgt_in, tgt_out = targets([[5, 6, 7], [9]], bos=93, eos=94)
    assert tgt_in.tolist() == [[93, 5, 6, 7], [93, 9, PAD, PAD]]
    assert tgt_out.tolist() == [[5, 6, 7, 94], [9, 94, PAD, PAD]]
    assert strip([5, 6, 94, 7, 8], eos=94, n_chars=92) == [5, 6]
    assert strip([93, 5, PAD, 6], eos=94, n_chars=92) == [5, 6]


def test_logical_targets_undo_visual_order():
    """Target CTC berurutan visual (taling di depan ka); model attention dilatih pada urutan LOGIS."""
    tok = Tokenizer.load(TOKENIZER_PATH)
    text = "ꦏꦺꦠ"                       # ke + ta: taling disimpan sesudah ka
    visual = torch.tensor(tok.encode(tok.to_visual(text)))
    assert visual.tolist() != tok.encode(text)

    class Base:
        lines = [text]

        def __len__(self):
            return 1

        def __getitem__(self, i):
            return torch.zeros(1, 96, 40), visual

    x, y = LogicalTargets(Base(), tok)[0]
    assert y.tolist() == tok.encode(text)
    assert LogicalTargets(Base(), tok).lines == [text]


def test_greedy_stops_at_max_len_and_pads_after_eos():
    m = tiny()
    out = m.greedy(torch.rand(3, 1, 96, 160), torch.tensor([40, 30, 20]), max_len=5)
    assert out.shape[0] == 3 and out.shape[1] <= 5
    for row in out.tolist():
        if m.eos in row:
            assert all(t == PAD for t in row[row.index(m.eos) + 1:])
