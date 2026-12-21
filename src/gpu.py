"""Batas pemakaian GPU untuk proses proyek ini. Server GPU dipakai bersama, jadi satu proses tidak boleh menghabiskannya.

Yang bisa dibatasi tanpa hak admin hanya MEMORI: `limit_gpu` membatasi memori CUDA proses ini ke sebagian memori kartu
(bawaan 70%, ubah lewat variabel lingkungan AKSARA_GPU_FRACTION, 1 = tanpa batas). Alokasi yang melewati batas gagal
dengan galat kehabisan memori di proses ini saja. Batas DAYA kartu (`nvidia-smi -pl`) dan batas beban butuh admin.
"""

import os

import torch

ENV = "AKSARA_GPU_FRACTION"
DEFAULT_FRACTION = 0.70
CEILING_ENV = "AKSARA_GPU_CEILING"
DEFAULT_CEILING = 0.75   # pemakaian memori kartu oleh SEMUA proses (milik siapa pun) sesudah proses ini masuk
MIN_FRACTION = 0.05      # di bawah ini tidak ada ruang yang berarti: proses berhenti dengan pesan, bukan gagal di tengah jalan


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
    free, total = torch.cuda.mem_get_info(index)
    fraction = room_fraction(fraction, (total - free) / total, gpu_ceiling())
    torch.cuda.set_per_process_memory_fraction(fraction, index)
    return fraction


def gpu_ceiling() -> float:
    raw = os.environ.get(CEILING_ENV, "").strip()
    value = float(raw) if raw else DEFAULT_CEILING
    if not 0 < value <= 1:
        raise ValueError(f"{CEILING_ENV} harus lebih dari 0 dan paling banyak 1, bukan {raw!r}")
    return value


def room_fraction(own: float, used: float, ceiling: float) -> float:
    """Batas untuk proses ini supaya memori kartu yang dipakai semua proses tidak melewati `ceiling`.

    `used` = bagian kartu yang sudah terpakai saat proses ini mulai (pemakai lain di server bersama). Batas proses ini =
    yang lebih kecil dari `own` dan sisa ruang di bawah `ceiling`. Yang diatur hanya proses ini: pemakai lain masih bisa
    menambah pemakaiannya sesudah itu."""
    fraction = min(own, ceiling - used)
    if fraction < MIN_FRACTION:
        raise RuntimeError(f"GPU sudah terpakai {used:.0%}; batas pemakaian bersama {ceiling:.0%} tidak menyisakan ruang. "
                           f"Tunggu sampai longgar, atau jalankan di CPU (CUDA_VISIBLE_DEVICES=\"\").")
    return fraction
