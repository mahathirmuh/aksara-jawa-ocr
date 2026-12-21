"""Pembanding dari keluarga recogniser lain (fase 12): attention encoder-decoder autoregresif.

CNN dan proyeksi persis seperti CRNN (tinggi 96 -> 3, lebar / 4), lalu encoder Transformer di atas fitur kolom dan
decoder Transformer autoregresif yang membaca URUTAN LOGIS Unicode langsung: perhatian (attention) tidak butuh target
yang monoton terhadap kolom citra, jadi reorder visual (taling) tidak dipakai. Dilatih dengan cross-entropy dan teacher
forcing (`src/train_seq2seq.py`), dibaca greedy.

Token: 0 = PAD, 1..N = charset tokenizer (indeks sama dengan CTC), N + 1 = BOS, N + 2 = EOS.
"""

import torch
from PIL import Image
from torch import nn

from src.dataset import H, to_tensor
from src.gpu import limit_gpu
from src.infer import normalize_polarity
from src.model import CRNN, TransformerCTC
from src.tokenizer import Tokenizer, nfc

PAD = 0


class AttnRecognizer(nn.Module):
    WIDTH_STRIDE = CRNN.WIDTH_STRIDE

    def __init__(self, n_chars: int, channels: tuple[int, int, int, int] = (32, 64, 128, 256), hidden: int = 256,
                 enc_layers: int = 2, dec_layers: int = 2, heads: int = 4, ff: int = 768, dropout: float = 0.1,
                 height: int = H):
        super().__init__()
        backbone = CRNN(n_chars + 1, channels, hidden, height)
        self.cnn, self.proj = backbone.cnn, backbone.proj
        self.height, self.feat_height = backbone.height, backbone.feat_height
        self.n_chars, self.hidden = n_chars, hidden
        self.bos, self.eos = n_chars + 1, n_chars + 2
        self.vocab = n_chars + 3
        enc = nn.TransformerEncoderLayer(hidden, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, norm=nn.LayerNorm(hidden), enable_nested_tensor=False)
        dec = nn.TransformerDecoderLayer(hidden, heads, ff, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, dec_layers, norm=nn.LayerNorm(hidden))
        self.embed = nn.Embedding(self.vocab, hidden, padding_idx=PAD)
        self.head = nn.Linear(hidden, self.vocab)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor | None = None):
        """(B, 1, H, W) -> memori (B, W // 4, hidden) dan mask frame padding (True = padding)."""
        if x.shape[2] != self.height:
            raise ValueError(f"Tinggi input {x.shape[2]}, harus {self.height}")
        f = self.cnn(x)
        b, c, h, t = f.shape
        f = self.proj(f.permute(0, 3, 1, 2).reshape(b, t, c * h))
        f = f + TransformerCTC.positions(t, self.hidden, f.device)
        mask = None
        if lengths is not None:
            mask = torch.arange(t, device=f.device).unsqueeze(0) >= lengths.to(f.device).clamp(1, t).unsqueeze(1)
        return self.encoder(f, src_key_padding_mask=mask), mask

    def decode(self, memory: torch.Tensor, memory_mask: torch.Tensor | None, tokens: torch.Tensor) -> torch.Tensor:
        """Token masukan (B, L) -> logit (B, L, vocab); posisi i hanya melihat token <= i."""
        n = tokens.shape[1]
        y = self.embed(tokens) * self.hidden ** 0.5 + TransformerCTC.positions(n, self.hidden, tokens.device)
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tokens.device), diagonal=1)
        out = self.decoder(y, memory, tgt_mask=causal, tgt_key_padding_mask=tokens == PAD,
                           memory_key_padding_mask=memory_mask)
        return self.head(out)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, mask = self.encode(x, lengths)
        return self.decode(memory, mask, tgt_in)

    @torch.no_grad()
    def greedy(self, x: torch.Tensor, lengths: torch.Tensor | None = None, max_len: int = 200) -> torch.Tensor:
        """Token keluaran (B, <= max_len) sesudah BOS; sesudah EOS diisi PAD."""
        memory, mask = self.encode(x, lengths)
        b = x.shape[0]
        tokens = torch.full((b, 1), self.bos, dtype=torch.long, device=x.device)
        done = torch.zeros(b, dtype=torch.bool, device=x.device)
        for _ in range(max_len):
            nxt = self.decode(memory, mask, tokens)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
            done |= nxt == self.eos
            if bool(done.all()):
                break
        return tokens[:, 1:]


def targets(seqs: list[list[int]], bos: int, eos: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher forcing: masukan [BOS] + y dan sasaran y + [EOS], dipad dengan PAD."""
    length = max(len(s) for s in seqs) + 1
    tgt_in = torch.full((len(seqs), length), PAD, dtype=torch.long)
    tgt_out = torch.full((len(seqs), length), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        tgt_in[i, 0] = bos
        tgt_in[i, 1:len(s) + 1] = torch.tensor(s, dtype=torch.long)
        tgt_out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_out[i, len(s)] = eos
    return tgt_in, tgt_out


def strip(ids: list[int], eos: int, n_chars: int) -> list[int]:
    """Token sampai EOS pertama, tanpa PAD/BOS."""
    out = []
    for i in ids:
        if i == eos:
            break
        if 0 < i <= n_chars:
            out.append(i)
    return out


def model_config(n_chars: int, channels, hidden: int, enc_layers: int, dec_layers: int, heads: int, ff: int) -> dict:
    return {"arch": "attn", "n_chars": n_chars, "channels": list(channels), "hidden": hidden, "enc_layers": enc_layers,
            "dec_layers": dec_layers, "heads": heads, "ff": ff}


def build_attn(config: dict) -> AttnRecognizer:
    return AttnRecognizer(config["n_chars"], tuple(config["channels"]), config["hidden"], config["enc_layers"],
                          config["dec_layers"], config["heads"], config["ff"])


def load_attn(path, device: str | torch.device = "cpu") -> tuple[AttnRecognizer, Tokenizer]:
    limit_gpu(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt["model_config"].get("arch") != "attn":
        raise ValueError(f"{path} bukan checkpoint attention")
    tok = Tokenizer([chr(int(cp[2:], 16)) for cp in ckpt["tokenizer"]["charset"]], ckpt["tokenizer"]["reorder"])
    model = build_attn(ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), tok


@torch.no_grad()
def predict_attn(img: Image.Image, model: AttnRecognizer, tok: Tokenizer, device: str | torch.device = "cpu",
                 max_len: int = 200) -> str:
    """Citra satu baris -> teks urutan logis (praproses sama dengan `src.infer.predict`, tanpa margin)."""
    x = to_tensor(normalize_polarity(img)).unsqueeze(0).to(device)
    ids = model.greedy(x, max_len=max_len)[0].tolist()
    return nfc(tok.decode(strip(ids, model.eos, model.n_chars)))
