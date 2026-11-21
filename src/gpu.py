"""Batas pemakaian GPU untuk proses proyek ini. Server GPU dipakai bersama, jadi satu proses tidak boleh menghabiskannya.

Yang bisa dibatasi tanpa hak admin hanya MEMORI: `limit_gpu` membatasi memori CUDA proses ini ke sebagian memori kartu
(bawaan 70%, ubah lewat variabel lingkungan AKSARA_GPU_FRACTION, 1 = tanpa batas). Alokasi yang melewati batas gagal
dengan galat kehabisan memori di proses ini saja. Batas DAYA kartu (`nvidia-smi -pl`) dan batas beban butuh admin.
"""

import os

import torch

ENV = "AKSARA_GPU_FRACTION"
DEFAULT_FRACTION = 0.70


def gpu_fraction() -> float:
    raw = os.environ.get(ENV, "").strip()
    value = float(raw) if raw else DEFAULT_FRACTION
    if not 0 < value <= 1:
        raise ValueError(f"{ENV} harus lebih dari 0 dan paling banyak 1, bukan {raw!r}")
    return value


def limit_gpu(device: str | torch.device) -> float | None:
    """Pasang batas memori untuk `device`. Mengembalikan pecahan yang dipasang, atau None bila bukan CUDA yang tersedia."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    fraction = gpu_fraction()
    # torch menolak "cuda" tanpa nomor di sini (ValueError), padahal itu perangkat bawaan src.train: beri nomor kartu aktif
    index = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(fraction, index)
    return fraction
