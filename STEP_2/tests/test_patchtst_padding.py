"""Unit test required by methodology V5-C4: PatchTST end replication padding.

Context L = 52, patch_len P = 8, stride S = 4, padding = 4 copies of the last value
=> 13 patches; patch 12 = inputs 45-52; patch 13 = inputs 49-52 + 4 x input 52.
No model is trained here; this only checks the tensor operation.
"""
import torch


def make_patches(x: torch.Tensor, patch_len: int = 8, stride: int = 4) -> torch.Tensor:
    """x: [batch, length] -> [batch, n_patches, patch_len], end replication padding by `stride`."""
    padded = torch.nn.ReplicationPad1d((0, stride))(x.unsqueeze(1)).squeeze(1)
    return padded.unfold(dimension=-1, size=patch_len, step=stride)


def test_patch_count_and_positions():
    x = torch.arange(1, 53, dtype=torch.float32).unsqueeze(0)   # values 1..52 = positions
    p = make_patches(x)
    assert p.shape == (1, 13, 8)
    assert p[0, 0].tolist() == list(range(1, 9))                # patch 1: positions 1-8
    assert p[0, 11].tolist() == list(range(45, 53))             # patch 12: positions 45-52
    assert p[0, 12].tolist() == [49, 50, 51, 52, 52, 52, 52, 52]  # patch 13: 49-52 + 4 copies


def test_neuralforecast_uses_same_padding():
    import inspect
    import neuralforecast.models.patchtst as m
    src = inspect.getsource(m)
    assert 'padding_patch = "end"' in src
    assert "nn.ReplicationPad1d((0, stride))" in src
