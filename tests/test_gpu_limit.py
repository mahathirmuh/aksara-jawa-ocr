"""Batas memori GPU proses proyek (src/gpu.py): bawaan 70%, hanya untuk CUDA yang tersedia."""

import pytest
import torch

from src import gpu


def test_default_fraction_is_three_quarters(monkeypatch):
    monkeypatch.delenv(gpu.ENV, raising=False)
    assert gpu.gpu_fraction() == 0.70
    monkeypatch.setenv(gpu.ENV, " ")
    assert gpu.gpu_fraction() == 0.70


def test_fraction_from_environment_and_its_bounds(monkeypatch):
    monkeypatch.setenv(gpu.ENV, "0.5")
    assert gpu.gpu_fraction() == 0.5
    monkeypatch.setenv(gpu.ENV, "1")
    assert gpu.gpu_fraction() == 1.0
    for bad in ("0", "1.01", "-0.2"):
        monkeypatch.setenv(gpu.ENV, bad)
        with pytest.raises(ValueError):
            gpu.gpu_fraction()


def test_cpu_and_missing_cuda_are_left_alone(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: calls.append(a))
    assert gpu.limit_gpu("cpu") is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert gpu.limit_gpu("cuda") is None
    assert calls == []


def test_cuda_device_gets_the_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda fraction, device: calls.append((fraction, str(device))))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (100, 100))   # kartu kosong: batas sendiri yang berlaku
    monkeypatch.delenv(gpu.ENV, raising=False)
    assert gpu.limit_gpu("cuda:0") == 0.70
    monkeypatch.setenv(gpu.ENV, "0.6")
    assert gpu.limit_gpu(torch.device("cuda")) == 0.6
    assert calls == [(0.70, "0"), (0.6, "3")]   # "cuda" tanpa nomor -> kartu aktif, bukan objek device yang ditolak torch


def test_limit_works_on_a_real_gpu_without_an_index():
    """Regresi 2026-11-21: torch.cuda.set_per_process_memory_fraction menolak torch.device("cuda") tanpa nomor, sehingga
    semua training di GPU gagal sejak batas dipasang. Tiruan di test lain tidak menangkapnya; test ini memakai torch asli."""
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("tanpa CUDA")
    assert 0 < gpu.limit_gpu("cuda") <= gpu.gpu_fraction()   # lebih kecil bila pemakai lain sedang memakai kartu
    assert 0 < gpu.limit_gpu(torch.device("cuda", 0)) <= gpu.gpu_fraction()


def test_training_and_loading_apply_the_limit(monkeypatch):
    """pick_device dan pemuat checkpoint adalah pintu masuk CUDA proyek ini: keduanya harus memasang batas."""
    from src import infer, seq2seq, train

    seen = []
    for module in (train, infer, seq2seq):
        monkeypatch.setattr(module, "limit_gpu", lambda device: seen.append(str(device)))
    assert train.pick_device("cpu") == torch.device("cpu")
    assert seen == ["cpu"]
    for loader in (infer.load_checkpoint, seq2seq.load_attn):
        with pytest.raises(FileNotFoundError):
            loader("tidak-ada.pt", "cpu")
    assert seen == ["cpu", "cpu", "cpu"]


def test_shared_ceiling_leaves_room_for_other_users(monkeypatch):
    """Permintaan user 2026-11-21: pemakaian memori kartu oleh semua proses tidak boleh melewati 75%."""
    import pytest

    assert gpu.room_fraction(0.70, 0.0, 0.75) == 0.70                      # kartu kosong: batas sendiri
    assert gpu.room_fraction(0.70, 0.30, 0.75) == pytest.approx(0.45)      # pemakai lain 30%: sisa sampai 75%
    assert gpu.room_fraction(0.20, 0.30, 0.75) == 0.20
    with pytest.raises(RuntimeError, match="GPU sudah terpakai"):
        gpu.room_fraction(0.70, 0.72, 0.75)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (56, 100))   # 44% sudah terpakai
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda fraction, device: calls.append(fraction))
    monkeypatch.delenv(gpu.ENV, raising=False)
    monkeypatch.delenv(gpu.CEILING_ENV, raising=False)
    assert gpu.limit_gpu("cuda") == pytest.approx(0.31) and calls == [pytest.approx(0.31)]
    monkeypatch.setenv(gpu.CEILING_ENV, "1.5")
    with pytest.raises(ValueError):
        gpu.gpu_ceiling()
