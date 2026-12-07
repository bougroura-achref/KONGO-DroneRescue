"""Bit-identical, much faster CPU replacement for F.max_pool2d(x, 3, 1, 1) inside policy.core (training only).

max is exact, and max_pool2d pads with -inf, so a separable shift-and-max gives identical values.
The submitted agent keeps F.max_pool2d (fewer graph ops); only training processes call install().
"""
import torch
import torch.nn.functional as F


def maxpool3(x):
    p = F.pad(x, (1, 1, 1, 1), value=float("-inf"))
    h = torch.maximum(torch.maximum(p[..., :, :-2], p[..., :, 1:-1]), p[..., :, 2:])
    return torch.maximum(torch.maximum(h[..., :-2, :], h[..., 1:-1, :]), h[..., 2:, :])


class _FastF:
    def __getattr__(self, name):
        return getattr(F, name)

    @staticmethod
    def max_pool2d(x, kernel_size, stride=None, padding=0, *a, **k):
        if kernel_size == 3 and stride == 1 and padding == 1 and not a and not k:
            return maxpool3(x)
        return F.max_pool2d(x, kernel_size, stride, padding, *a, **k)


def install(policy_module):
    policy_module.F = _FastF()
