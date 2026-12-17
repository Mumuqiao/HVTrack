# Copyright (c) Facebook, Inc. and its affiliates. MIT license.
"""Pointwise layers adapted from CXTrack3D's PointNet++ utilities."""

import itertools

from torch import nn


def _norm(channels, dimension):
    norm = nn.BatchNorm1d if dimension == 1 else nn.BatchNorm2d
    block = nn.Sequential()
    block.add_module("bn", norm(channels))
    return block


def point_mlp(*channels, spatial=False, pre_norm=False):
    """Shared edge MLP (2D) or point head (1D, linear final layer)."""
    net = nn.Sequential()
    if pre_norm:
        net.append(_norm(channels[0], 1))
        net.append(nn.ReLU(inplace=True))
    for i, (cin, cout) in enumerate(itertools.pairwise(channels)):
        linear = not spatial and i == len(channels) - 2
        conv = (nn.Conv2d if spatial else nn.Conv1d)(cin, cout, 1, bias=linear)
        nn.init.kaiming_normal_(conv.weight)
        block = nn.Sequential()
        block.add_module("conv", conv)
        if linear:
            nn.init.zeros_(conv.bias)
        else:
            block.add_module("bn", _norm(cout, 2 if spatial else 1))
            block.add_module("activation", nn.ReLU(inplace=True))
        net.add_module(f"layer{i}" if spatial else str(len(net)), block)
    return net
