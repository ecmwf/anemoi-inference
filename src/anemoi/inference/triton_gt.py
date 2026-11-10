# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Triton graph transformer attention for models from older anemoi-models releases.

Older anemoi-models releases (for example 0.9.x) use only the PyG
GraphTransformerConv. The PyG version uses scatter operations. These
operations are not deterministic on the GPU.

This module contains a copy of the forward Triton kernel from newer
anemoi-models releases (anemoi/models/triton/gt.py). Use
``patch_graph_transformer_convs`` to replace each PyG GraphTransformerConv
in a loaded model with ``TritonGraphTransformerConv``.

The kernel uses one program for each destination node. Each program
adds the contributions of the edges in a fixed order. Thus, the result
is deterministic.

This module supports inference only. It does not supply a backward pass.
"""

import logging

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch import nn

LOG = logging.getLogger(__name__)


@triton.jit
def _build_masks_and_offsets(H: tl.constexpr, C: tl.constexpr, H_pad: tl.constexpr, C_pad: tl.constexpr):
    """Make the masks and offsets for H and C values that are not powers of 2."""
    H_mask = True
    H_C_mask = True

    if H == H_pad and C == C_pad:
        H_C_off = tl.arange(0, H * C)

    elif H == H_pad:
        C_pad_off = tl.arange(0, C_pad)[None, :]
        H_off = tl.arange(0, H)[:, None]
        H_C_mask_2d = (C_pad_off < C) & (H_off < H)
        H_C_mask = tl.reshape(H_C_mask_2d, (H * C_pad,))
        H_C_off = tl.reshape(H_off * C + C_pad_off, (H * C_pad,))

    else:
        H_pad_off = tl.arange(0, H_pad)[:, None]
        C_pad_off = tl.arange(0, C_pad)[None, :]
        H_mask = tl.arange(0, H_pad) < H
        H_C_mask_2d = (C_pad_off < C) & (H_pad_off < H)
        H_C_mask = tl.reshape(H_C_mask_2d, (H_pad * C_pad,))
        H_C_off = tl.reshape(H_pad_off * C + C_pad_off, (H_pad * C_pad,))

    return H_mask, H_C_mask, H_C_off


@triton.jit
def _gt_fwd(
    Q_ptr,  # [N_dst, H, C]
    K_ptr,  # [N_src, H, C]
    V_ptr,  # [N_src, H, C]
    E_ptr,  # [M, H, C]
    M_ptr,  # [N_dst, H]
    ROW_ptr,  # [M]
    COLPTR_ptr,  # [N_dst+1]
    OUT_ptr,  # [N_dst, H, C]
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    out_dtype: tl.constexpr,
):
    """Calculate the attention output for one destination node (online softmax)."""
    dst_idx = tl.program_id(0)
    if dst_idx >= N_dst:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    H_mask, H_C_mask, H_C_off = _build_masks_and_offsets(H, C, H_pad, C_pad)

    dst_off = dst_idx * H * C + H_C_off

    neigh_start = tl.load(COLPTR_ptr + dst_idx)
    neigh_end = tl.load(COLPTR_ptr + dst_idx + 1)
    num_edges = neigh_end - neigh_start

    if num_edges == 0:
        zeros = tl.zeros((H_pad,), dtype=tl.float32)
        tl.store(M_ptr + dst_idx * H + tl.arange(0, H_pad), zeros, mask=H_mask)
        zeros = tl.zeros((H_pad * C_pad,), dtype=out_dtype)
        tl.store(OUT_ptr + dst_off, zeros, mask=H_C_mask)
        return

    q = tl.load(Q_ptr + dst_off, mask=H_C_mask).to(tl.float32).reshape((H_pad, C_pad))
    acc = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    l_i = tl.zeros((H_pad,), dtype=tl.float32)
    m_i = tl.full((H_pad,), value=-float("inf"), dtype=tl.float32)

    edge_ptr = E_ptr + neigh_start * H * C + H_C_off
    e_idx = neigh_start
    qk_scale: tl.constexpr = 1.0 / tl.sqrt(float(C))

    for _ in range(num_edges):
        e = tl.load(edge_ptr, mask=H_C_mask).to(tl.float32).reshape((H_pad, C_pad))
        src_idx = tl.load(ROW_ptr + e_idx)
        src_off = src_idx * H * C + H_C_off
        k = tl.load(K_ptr + src_off, mask=H_C_mask).to(tl.float32).reshape((H_pad, C_pad))
        v = tl.load(V_ptr + src_off, mask=H_C_mask).to(tl.float32).reshape((H_pad, C_pad))

        k_e = k + e
        v_e = v + e

        qk = tl.sum(q * k_e, axis=-1) * qk_scale

        m_ij = tl.maximum(m_i, qk)
        alpha_ij = tl.exp(qk - m_ij)
        correction = tl.exp(m_i - m_ij)

        acc = acc * correction[:, None]
        l_i = l_i * correction

        acc = acc + alpha_ij[:, None] * v_e
        l_i = l_i + alpha_ij
        m_i = m_ij

        edge_ptr += H * C
        e_idx += 1

    acc = acc / l_i[:, None]
    tl.store(OUT_ptr + dst_off, acc.to(out_dtype).reshape(H_pad * C_pad), mask=H_C_mask)

    m_i += tl.log(l_i)
    tl.store(M_ptr + dst_idx * H + tl.arange(0, H_pad), m_i, mask=H_mask)


def _edge_index_to_csc(edge_index: Tensor, num_dst: int) -> tuple[Tensor, Tensor, Tensor]:
    """Sort the edges by destination node and make the CSC pointers.

    Parameters
    ----------
    edge_index : Tensor
        Edge indices (source, destination), shape [2, M].
    num_dst : int
        Number of destination nodes.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        The source node of each sorted edge, the CSC column pointers and the
        permutation from the initial edge order to the sorted edge order.
    """
    perm = torch.argsort(edge_index[1], stable=True)
    row = edge_index[0].index_select(0, perm).contiguous()
    col = edge_index[1].index_select(0, perm)
    # The column is sorted. Thus, searchsorted gives the CSC pointers with no atomic operations.
    nodes = torch.arange(num_dst + 1, dtype=col.dtype, device=col.device)
    colptr = torch.searchsorted(col, nodes)
    return row, colptr, perm


class TritonGraphTransformerConv(nn.Module):
    """Graph transformer attention that uses the Triton kernel.

    The forward signature is the same as the signature of the PyG
    GraphTransformerConv in anemoi-models 0.9.x. Thus, this module can
    replace it in a loaded model.
    """

    def __init__(self, out_channels: int):
        super().__init__()
        self.out_channels = out_channels

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edge_attr: Tensor,
        edge_index: Tensor,
        size=None,
    ) -> Tensor:
        """Calculate the attention output for each destination node.

        Parameters
        ----------
        query : Tensor
            Query, shape [N_dst, H, C].
        key : Tensor
            Key, shape [N_src, H, C].
        value : Tensor
            Value, shape [N_src, H, C].
        edge_attr : Tensor
            Edge features, shape [M, H, C].
        edge_index : Tensor
            Edge indices (source, destination), shape [2, M].
        size : tuple[int, int], optional
            Number of source and destination nodes. This module does not use it.

        Returns
        -------
        Tensor
            Attention output, shape [N_dst, H, C], with the dtype of the query.
        """
        n_dst, heads, channels = query.shape
        row, colptr, perm = _edge_index_to_csc(edge_index, n_dst)
        edge_attr = edge_attr.index_select(0, perm)

        q, k, v, e = (t.contiguous() for t in (query, key, value, edge_attr))

        out = torch.empty((n_dst, heads, channels), device=q.device, dtype=torch.float32)
        m = torch.empty((n_dst, heads), device=q.device, dtype=torch.float32)

        _gt_fwd[(n_dst,)](q, k, v, e, m, row, colptr, out, n_dst, heads, channels, tl.float32)

        return out.to(query.dtype)


def patch_graph_transformer_convs(model: nn.Module) -> int:
    """Replace each PyG GraphTransformerConv in the model with the Triton version.

    Parameters
    ----------
    model : nn.Module
        The loaded model.

    Returns
    -------
    int
        The number of replaced modules.
    """
    from anemoi.models.layers.conv import GraphTransformerConv

    count = 0
    for name, module in model.named_modules():
        conv = getattr(module, "conv", None)
        if isinstance(conv, GraphTransformerConv):
            module.conv = TritonGraphTransformerConv(out_channels=conv.out_channels)
            count += 1
            LOG.debug("Triton graph transformer attention: replaced %s.conv", name)

    LOG.info("Triton graph transformer attention: replaced %d GraphTransformerConv modules", count)
    return count
