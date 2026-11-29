#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dense and sparse/offloaded Landmark classification layers.

This module provides dense and sparse/offloaded Landmark classifiers.

Main goals
----------
1) External I/O compatible:
   - `computeDist(x, return_aux=False)` returns distances and optional auxiliary tensors.
   - `forward(x, y, return_details=False, lm_chunk_size=None)` returns classification results and optional details.
2) Single straight-line main flow:
   batch index/encode -> unique table lookup -> (optionally chunked) kernel+aggregate -> CE -> ElasticNet(hit-only)
3) Execution and parameter options:
   - `w_per_feature`: per-feature bandwidth vs scalar bandwidth
   - `vote_per_comb`: per-combination vote table vs global voteWeight
   - `dedup_ids`: batch-level id deduplication
   - `lm_chunk_size`: landmark-dimension chunking
   - `expand_on`: where to expand unique->batch ("offload" or "compute")
   - `checkpoint_chunks`: activation checkpointing per landmark chunk (training only)

Why `expand_on` matters
----------------------
- `offload_device` controls where the large tables (pos/w/vote_per_comb) live.
  It can be "cpu" (save VRAM) or "cuda" (better utilization, needs VRAM).

- `expand_on` controls where we apply the inverse index `inv` (unique->batch expansion):
  - "offload" : expand on offload_device, then transfer batch-sized chunks.
  - "compute" : transfer unique-sized chunks, then expand on compute device (often GPU).

For `U/B` small (many repeated ids), "compute" can significantly reduce transfer volume.

Why `checkpoint_chunks` matters
------------------------------
Even with landmark chunking, training can still retain a lot of activation memory because
PyTorch must keep the per-chunk computation graphs until backward. With checkpointing,
we avoid saving most per-chunk activations and recompute them in backward.

Notes
-----
- "sparse" refers to sparse gradients for the large tables via `F.embedding(..., sparse=True)`.
- Chunking reduces *intermediate* VRAM by not materializing full `[B, C, L, nCon]` on GPU.

"""

from __future__ import annotations

from common.cli_help import t as _t
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint


# ==========================
# Data containers (tiny)
# ==========================

@dataclass
class _BatchIndex:
    """All indexing-related tensors for a batch."""

    # on compute device (usually GPU)
    x_continue: torch.Tensor  # [B, nCon]

    # on offload_device (cpu or cuda)
    ids_off: torch.Tensor     # [B]
    uniq_off: torch.Tensor    # [U]
    inv_off: Optional[torch.Tensor]  # [B] or None


@dataclass
class _UniqueTables:
    """Unique-row table values on offload_device."""

    pos_u: torch.Tensor                 # [U, C*L*nCon]
    w_u: torch.Tensor                   # [U, C*L*(nCon or 1)]
    vote_u: Optional[torch.Tensor]      # [U, C*L] or None


@dataclass
class _UniqueViews:
    """Reshaped (viewed) unique-row tables for easy slicing."""

    pos_u_4d: torch.Tensor              # [U, C, L, nCon]
    w_u_4d: torch.Tensor                # [U, C, L, (nCon or 1)]
    vote_u_3d: Optional[torch.Tensor]   # [U, C, L] or None


# ==========================
# Kernel + Aggregation
# ==========================

class _LandmarkKernel:
    """Unified landmark scoring kernel.

    This class is the only place where "distance / similarity" is defined.
    Dense and sparse lines both call this same function.

    Unified output contract
    -----------------------
    Every built-in kernel must return:

        score: [B, C, chunkL]

    with the same semantic direction:

        higher is better
        best  ≈ 1
        worst ≈ 0

    That convention is important because the downstream aggregator is shared:

        logits += score * vote

    Therefore, raw quantities such as Euclidean distance (where smaller is better)
    are converted into affinity-like scores inside this class.

    Symbols
    -------
    B      : batch size
    C      : number of classes
    chunkL : number of landmarks in the current chunk
    nCon   : number of continuous features

    Inputs
    ------
    x_continue : [B, nCon]
        Normalized continuous input features.

    pos_chunk : [B, C, chunkL, nCon]
        Landmark positions selected for the current batch and landmark chunk.

    w_chunk : [B, C, chunkL, nCon] or [B, C, chunkL, 1]
        Feature-wise or scalar bandwidth/weight.

    Supported kernels and formulas
    ------------------------------

    1) rbf / rbf_like
        z        = w * (x - pos)
        energy   = mean(z^2, dim=features)
        score    = exp(-energy)

        Range: (0, 1], approximately.
        Larger score means x is closer to the landmark.

    2) euclidean / l2
        z        = w * (x - pos)
        d        = sqrt(mean(z^2, dim=features) + eps)
        score    = 1 / (1 + d)

        Raw Euclidean distance is smaller-is-better, so we convert it to
        higher-is-better affinity.

    3) cosine / cos
        xw       = w * x
        pw       = w * pos
        cos      = dot(xw, pw) / (||xw|| * ||pw|| + eps)
        score    = (cos + 1) / 2

        Raw cosine is in [-1, 1]. We shift it to [0, 1] so it matches the
        shared aggregator convention.

    4) poly / polynomial
        base     = shifted_cosine = (cos + 1) / 2
        score    = (gamma * base + coef0) ** degree

        This is intentionally based on shifted cosine rather than raw dot
        product, because raw dot-product polynomial kernels can become very
        large and are harder to keep in the "best≈1, worst≈0" convention.

    5) custom
        custom_kernel(x_continue, pos_chunk, w_chunk, **kernel_kwargs)

        Required input shapes received by custom_kernel:
            x_continue : [B, nCon]
            pos_chunk  : [B, C, chunkL, nCon]
            w_chunk    : [B, C, chunkL, nCon] or [B, C, chunkL, 1]

        Required return shape:
            score      : [B, C, chunkL]

        Required return semantics:
            higher is better
            preferably non-negative
            preferably on a controlled scale, ideally close to [0, 1]

        The tool does NOT reinterpret custom outputs. If a custom function
        returns raw distance, the user must convert it to a higher-is-better
        score inside the custom function.

    Common kernel_kwargs
    --------------------
    z_cap : float | None
        Optional cap for feature-wise weighted residual z = w * (x - pos).
        Used by rbf/euclidean.
        If z_cap=5.0, each feature contribution z is clipped into [-5, 5]
        before squaring.

    eps : float
        Numerical epsilon for norms and sqrt operations.

    degree, gamma, coef0:
        Polynomial-kernel parameters.
    """

    @staticmethod
    def _weighted_residual(
        x_continue: torch.Tensor,
        pos_chunk: torch.Tensor,
        w_chunk: torch.Tensor,
        z_cap: float | None = None,
    ) -> torch.Tensor:
        """Return feature-wise weighted residual z = w * (x - pos).

        Shape flow
        ----------
        x_continue : [B, nCon]
        x broadcast: [B, 1, 1, nCon]
        pos_chunk  : [B, C, chunkL, nCon]
        w_chunk    : [B, C, chunkL, nCon] or [B, C, chunkL, 1]
        z          : [B, C, chunkL, nCon]

        If z_cap is given, the cap is applied before square/mean aggregation.
        This limits single-feature explosions before they dominate the whole
        landmark score.
        """
        diff = x_continue[:, None, None, :] - pos_chunk
        z = w_chunk * diff
        if z_cap is not None:
            z = z.clamp(min=-z_cap, max=z_cap)
        return z

    @staticmethod
    def _shifted_cosine(
        x_continue: torch.Tensor,
        pos_chunk: torch.Tensor,
        w_chunk: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """Return shifted, weighted cosine similarity.

        Formula
        -------
            xw    = w * x
            pw    = w * pos
            cos   = dot(xw, pw) / (||xw|| * ||pw|| + eps)
            score = (cos + 1) / 2

        Shape flow
        ----------
        x_continue : [B, nCon]
        x          : [B, 1, 1, nCon] -> broadcast against pos/w
        xw, pw     : [B, C, chunkL, nCon]
        numerator  : [B, C, chunkL]
        x_norm     : [B, C, chunkL]
        p_norm     : [B, C, chunkL]
        score      : [B, C, chunkL]

        Note
        ----
        If w is scalar per landmark ([B,C,chunkL,1]), the scalar mostly cancels
        in cosine. If w is per-feature ([B,C,chunkL,nCon]), this becomes
        feature-weighted cosine.
        """
        x = x_continue[:, None, None, :]  # [B,1,1,nCon] -> broadcast to [B,C,chunkL,nCon]
        xw = w_chunk * x
        pw = w_chunk * pos_chunk

        numerator = (xw * pw).sum(dim=-1)  # [B,C,chunkL]
        x_norm = xw.square().sum(dim=-1).clamp_min(eps).sqrt()
        p_norm = pw.square().sum(dim=-1).clamp_min(eps).sqrt()
        cos = numerator / (x_norm * p_norm + eps)
        cos = cos.clamp(min=-1.0, max=1.0)
        return 0.5 * (cos + 1.0)

    @staticmethod
    def score(
        x_continue: torch.Tensor,
        pos_chunk: torch.Tensor,
        w_chunk: torch.Tensor,
        kernel: str = "rbf",
        kernel_kwargs: dict | None = None,
        custom_kernel=None,
    ) -> torch.Tensor:
        """Compute landmark score for one batch/chunk.

        Input shapes
        ------------
        x_continue : [B, nCon]
        pos_chunk  : [B, C, chunkL, nCon]
        w_chunk    : [B, C, chunkL, nCon] or [B, C, chunkL, 1]

        Output shape
        ------------
        score       : [B, C, chunkL]

        Output semantics
        ----------------
        All built-in kernels return higher-is-better scores.
        The custom kernel must follow the same rule.
        """
        kwargs = {} if kernel_kwargs is None else dict(kernel_kwargs)
        kernel = str(kernel).lower().strip()
        eps = float(kwargs.get("eps", 1e-8))

        if kernel in {"rbf", "rbf_like", "rbf-like"}:
            # RBF-like affinity:
            #   z      : [B,C,chunkL,nCon]
            #   energy : [B,C,chunkL]
            #   score  : [B,C,chunkL], exp(-energy)
            z = _LandmarkKernel._weighted_residual(
                x_continue,
                pos_chunk,
                w_chunk,
                z_cap=kwargs.get("z_cap", None),
            )
            return (-1.0 * z.square().mean(dim=-1)).exp()

        if kernel in {"euclidean", "l2"}:
            # Euclidean distance converted to affinity:
            #   d     : [B,C,chunkL], smaller is better
            #   score : [B,C,chunkL], 1/(1+d), larger is better
            z = _LandmarkKernel._weighted_residual(
                x_continue,
                pos_chunk,
                w_chunk,
                z_cap=kwargs.get("z_cap", None),
            )
            d = z.square().mean(dim=-1).add(eps).sqrt()
            return 1.0 / (1.0 + d)

        if kernel in {"cosine", "cos"}:
            # Shifted weighted cosine:
            #   raw cosine in [-1,1] -> score in [0,1]
            return _LandmarkKernel._shifted_cosine(x_continue, pos_chunk, w_chunk, eps=eps)

        if kernel in {"poly", "polynomial"}:
            # Polynomial score based on shifted cosine:
            #   base  : [B,C,chunkL], roughly [0,1]
            #   score : (gamma * base + coef0) ** degree
            #
            # Defaults:
            #   degree=2, gamma=1.0, coef0=0.0
            # which gives score = shifted_cosine^2.
            base = _LandmarkKernel._shifted_cosine(x_continue, pos_chunk, w_chunk, eps=eps)
            degree = kwargs.get("degree", 2)
            gamma = kwargs.get("gamma", 1.0)
            coef0 = kwargs.get("coef0", 0.0)
            return (gamma * base + coef0).pow(degree)

        if kernel == "custom":
            # custom_kernel must return [B,C,chunkL] and must already be higher-is-better.
            # No normalization or direction conversion is applied here.
            if custom_kernel is None:
                raise ValueError(_t('terminal_kernel_custom_requires_custom_kernel_to_be_provided_7ec8c79b'))
            return custom_kernel(x_continue, pos_chunk, w_chunk, **kwargs)

        raise ValueError(_t('terminal_unsupported_kernel_p0_d04a583f', p0=f'{kernel!r}'))


# Public alias for the shared kernel implementation.
_RBFKernel = _LandmarkKernel

class _VoteAggregator:
    """Aggregate dist into logits."""

    @staticmethod
    def contrib_vote_per_comb(dist_chunk: torch.Tensor, vote_chunk: torch.Tensor) -> torch.Tensor:
        # dist_chunk: [B,C,chunkL], vote_chunk: [B,C,chunkL]
        return torch.einsum("bcl,bcl->bc", dist_chunk, vote_chunk.relu())

    @staticmethod
    def contrib_global_vote(dist_chunk: torch.Tensor, vote_weight_slice: torch.Tensor) -> torch.Tensor:
        # dist_chunk: [B,C,chunkL], vote_weight_slice: [C,chunkL]
        return torch.einsum("bcl,cl->bc", dist_chunk, vote_weight_slice.relu())


# ==========================
# Regularization
# ==========================

class _ElasticNet:
    """Hit-only elastic net.

    reg = lam * (alpha * L1 + (1-alpha) * L2)

    Important:
      - We apply it ONLY on "hit" rows (unique rows in the current batch),
        so it does NOT densify the gradients of the large tables.
    """

    @staticmethod
    def on_tensor(hit_u: torch.Tensor, lam: float, alpha: float) -> torch.Tensor:
        if lam <= 0.0:
            return torch.zeros((), device=hit_u.device, dtype=hit_u.dtype)
        alpha = float(alpha)
        l1 = hit_u.abs().mean()
        l2 = hit_u.pow(2).mean()
        return lam * (alpha * l1 + (1.0 - alpha) * l2)


# ==========================
# Main module
# ==========================

class ClsModelLandMarkSparseOffload(nn.Module):
    """LandMark layer with sparse embedding grads + optional LM chunking.

    - `offload_device`: where big tables live ("cpu"/"cuda").
    - `expand_on`: where to expand unique->batch ("offload"/"compute").
    - `checkpoint_chunks`: activation checkpoint per landmark chunk (training only).
    - `kernel` / `kernel_kwargs` / `custom_kernel`: unified scoring kernel interface.
    - `rbf_z_cap`: shortcut for kernel_kwargs["z_cap"].
    """

    def __init__(
        self,
        feaLen,
        numCls,
        discreteNumList,
        numLM=32,
        discreteMask=None,
        continueMask=None,
        updateMu=True,
        updateStd=False,

        # where big tables live
        offload_device="cpu",

        pin_offload=True,
        w_per_feature=True,
        vote_per_comb=False,
        dedup_ids=True,
        dtype=torch.float32,

        # ===== Elastic Net (hit-only) =====
        elastic_global_lam=0.0,
        elastic_global_alpha=0.5,
        elastic_pos_lam=None,
        elastic_pos_alpha=None,
        elastic_w_lam=None,
        elastic_w_alpha=None,
        elastic_vote_lam=None,       # only effective when vote_per_comb=True
        elastic_vote_alpha=None,

        # ===== LM chunking (optional) =====
        lm_chunk_size=None,

        # ===== expand strategy =====
        # "offload" (default): expand unique->batch on offload_device
        # "compute":          transfer unique chunks, expand on compute device (often GPU)
        expand_on: str = "offload",

        # ===== NEW: checkpoint per chunk (training only) =====
        checkpoint_chunks: bool = False,

        # ===== Unified scoring kernel =====
        # The default uses an RBF-like scoring kernel.
        kernel: str = "rbf",
        kernel_kwargs: dict | None = None,
        custom_kernel=None,

        # Shortcut for kernel_kwargs["z_cap"].
        # If None: do not modify kernel_kwargs.
        rbf_z_cap: float | None = None,
    ):
        super().__init__()

        # ---------- public switches ----------
        self.numCls = int(numCls)
        self.numLM = int(numLM)
        self.discreteNumList = list(map(int, discreteNumList))
        self.pin_offload = bool(pin_offload)
        self.w_per_feature = bool(w_per_feature)
        self.vote_per_comb = bool(vote_per_comb)
        self.dedup_ids = bool(dedup_ids)
        self.dtype = dtype
        self.checkpoint_chunks = bool(checkpoint_chunks)

        # Unified scoring kernel config. Keep rbf_z_cap as a shortcut.
        self.kernel = str(kernel).lower().strip()
        self.kernel_kwargs = {} if kernel_kwargs is None else dict(kernel_kwargs)
        if rbf_z_cap is not None and "z_cap" not in self.kernel_kwargs:
            self.kernel_kwargs["z_cap"] = rbf_z_cap
        self.custom_kernel = custom_kernel
        self.rbf_z_cap = self.kernel_kwargs.get("z_cap", None)

        self.lm_chunk_size = None if lm_chunk_size is None else int(lm_chunk_size)

        # ---------- offload device (tables live here) ----------
        self.offload_device = torch.device(offload_device)

        # ---------- expand strategy ----------
        expand_on = str(expand_on).lower().strip()
        if expand_on in {"cpu", "offload", "table"}:
            self.expand_on = "offload"
        elif expand_on in {"gpu", "compute"}:
            self.expand_on = "compute"
        else:
            raise ValueError(_t('terminal_expand_on_must_be_one_of_offload_compute_or_synonyms_cpu_gpu_bcdfa801'))

        # ---------- elastic net hyperparams ----------
        self.elastic_pos_lam = float(elastic_global_lam if elastic_pos_lam is None else elastic_pos_lam)
        self.elastic_pos_alpha = float(elastic_global_alpha if elastic_pos_alpha is None else elastic_pos_alpha)
        self.elastic_w_lam = float(elastic_global_lam if elastic_w_lam is None else elastic_w_lam)
        self.elastic_w_alpha = float(elastic_global_alpha if elastic_w_alpha is None else elastic_w_alpha)
        self.elastic_vote_lam = float(elastic_global_lam if elastic_vote_lam is None else elastic_vote_lam)
        self.elastic_vote_alpha = float(elastic_global_alpha if elastic_vote_alpha is None else elastic_vote_alpha)

        # ---------- 1) masks -> index list (buffers) ----------
        def _to_index(x, name: str):
            if x is None:
                return None
            x = torch.as_tensor(x)
            if x.dtype == torch.bool:
                return x.nonzero(as_tuple=False).flatten().long()
            return x.long().flatten()

        disc_idx = _to_index(discreteMask, "discreteMask")
        cont_idx = _to_index(continueMask, "continueMask")
        if disc_idx is None and cont_idx is None:
            raise ValueError(_t('model_discrete_masks_required'))

        all_idx = torch.arange(feaLen, dtype=torch.long)
        if disc_idx is None:
            mask = torch.ones(feaLen, dtype=torch.bool)
            mask[cont_idx] = False
            disc_idx = all_idx[mask]
        if cont_idx is None:
            mask = torch.ones(feaLen, dtype=torch.bool)
            mask[disc_idx] = False
            cont_idx = all_idx[mask]

        self.register_buffer("discrete_idx", disc_idx, persistent=True)
        self.register_buffer("continue_idx", cont_idx, persistent=True)

        self.nCon = int(self.continue_idx.numel())
        self.nDis = int(self.discrete_idx.numel())
        if self.nDis != len(self.discreteNumList):
            raise ValueError(_t('model_discrete_feature_count_mismatch', features=self.nDis, values=len(self.discreteNumList)))

        # ---------- 2) normalization params (small; move with model.to(...)) ----------
        self.mu = nn.Parameter(torch.zeros(self.nCon, dtype=torch.float32), requires_grad=updateMu)
        self.std = nn.Parameter(torch.ones(self.nCon, dtype=torch.float32), requires_grad=updateStd)

        # ---------- 3) mixed-radix encoding buffers ----------
        if self.nDis > 0:
            sizes = torch.tensor(self.discreteNumList, dtype=torch.long)
            strides = torch.ones_like(sizes)
            prod = 1
            for i in range(self.nDis - 1, -1, -1):
                strides[i] = prod
                prod *= int(sizes[i])
            self.register_buffer("disc_sizes", sizes, persistent=True)
            self.register_buffer("disc_strides", strides, persistent=True)
            self.nComb = int(prod)
        else:
            self.register_buffer("disc_sizes", torch.empty(0, dtype=torch.long), persistent=True)
            self.register_buffer("disc_strides", torch.empty(0, dtype=torch.long), persistent=True)
            self.nComb = 1

        # ---------- 4) big tables on offload_device ----------
        pos_dim = self.numCls * self.numLM * self.nCon
        w_dim = self.numCls * self.numLM * (self.nCon if self.w_per_feature else 1)
        vote_dim = self.numCls * self.numLM

        self.pos_weight = nn.Parameter(
            torch.randn(self.nComb, pos_dim, device=self.offload_device, dtype=self.dtype)
        )
        self.w_weight = nn.Parameter(
            torch.ones(self.nComb, w_dim, device=self.offload_device, dtype=self.dtype) * 1e-3
        )

        if self.vote_per_comb:
            self.vote_weight = nn.Parameter(
                torch.ones(self.nComb, vote_dim, device=self.offload_device, dtype=self.dtype) * 1.0
            )
        else:
            self.voteWeight = nn.Parameter(torch.ones([self.numCls, self.numLM], dtype=torch.float32) * 1.0)

        if torch.cuda.is_available() and self.offload_device.type == "cpu" and self.pin_offload:
            with torch.no_grad():
                self.pos_weight.data = self.pos_weight.data.pin_memory()
                self.w_weight.data = self.w_weight.data.pin_memory()
                if self.vote_per_comb:
                    self.vote_weight.data = self.vote_weight.data.pin_memory()

        self.loss = nn.CrossEntropyLoss(label_smoothing=0.1, reduction="sum")

    # ------------------------------------------------------------------
    # Device management: keep big tables fixed on offload_device when model.to(...)
    # ------------------------------------------------------------------
    def _apply(self, fn):
        # Purpose: override `.to()` / `.cuda()` behavior.
        # - Small params/buffers follow module device (mu/std, masks, etc.).
        # - Big tables (pos_weight / w_weight / vote_weight) stay pinned on `offload_device`
        #   to avoid accidental VRAM blow-up when calling model.to('cuda').
        # Mechanism: temporarily remove big-table parameters from self._parameters, call super()._apply(fn),
        # then put them back unchanged.
        pos = self.pos_weight
        w = self.w_weight
        vote = self.vote_weight if self.vote_per_comb else None

        del self._parameters["pos_weight"]
        del self._parameters["w_weight"]
        if self.vote_per_comb:
            del self._parameters["vote_weight"]

        super()._apply(fn)

        self._parameters["pos_weight"] = pos
        self._parameters["w_weight"] = w
        if self.vote_per_comb:
            self._parameters["vote_weight"] = vote
        return self

    # ------------------------------------------------------------------
    # Stats helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def normByTrainData(self, x: torch.Tensor):
        # Purpose: estimate normalization statistics for continuous features from training data.
        # Input:  x: [B, feaLen]
        # Steps:
        #  1) x_continue = x[:, continue_idx] -> [B, nCon]
        #  2) mu = mean(x_continue, dim=0) -> [nCon]
        #  3) std = std(x_continue, dim=0) -> [nCon], clamp to avoid divide-by-zero
        #  4) copy into self.mu/self.std (keeps their current device)
        x_continue = x.index_select(1, self.continue_idx.to(x.device)).float()
        mu = x_continue.mean(dim=0).to(self.mu.device)
        std = x_continue.std(dim=0).to(self.std.device).clamp_min(1e-6)
        self.mu.data.copy_(mu)
        self.std.data.copy_(std)

    # ------------------------------------------------------------------
    # 1) ID encoding (mixed radix)
    # ------------------------------------------------------------------
    def _encode_discrete_id(self, x_discrete_long: torch.Tensor) -> torch.Tensor:
        if x_discrete_long.numel() == 0:
            return torch.zeros(x_discrete_long.size(0), dtype=torch.long, device=x_discrete_long.device)

        sizes = self.disc_sizes.to(x_discrete_long.device)
        if torch.any(x_discrete_long < 0) or torch.any(x_discrete_long >= sizes.unsqueeze(0)):
        # Purpose: encode multiple discrete features into a single mixed-radix id.
        # Input:  x_discrete_long: [B, nDis] (each column i in [0, disc_sizes[i]-1])
        # Output: comb_id: [B] long in [0, nComb-1]
        # Rule (mixed radix): comb_id[b] = sum_i x[b,i] * disc_strides[i]
        # where disc_strides[i] = prod_{j>i} disc_sizes[j].
        # This id indexes the big tables: pos_weight[comb_id], w_weight[comb_id], vote_weight[comb_id].
            raise ValueError(_t('model_discrete_value_out_of_range'))

        strides = self.disc_strides.to(x_discrete_long.device)
        return (x_discrete_long * strides.unsqueeze(0)).sum(dim=-1)

    # ------------------------------------------------------------------
    # 2) Batch indexing / encoding
    # ------------------------------------------------------------------
    def _make_batch_index(self, x: torch.Tensor) -> _BatchIndex:
        dev = x.device
        B = x.size(0)

        x_continue = x.index_select(1, self.continue_idx.to(dev)).float()
        x_continue = (x_continue - self.mu.to(dev).unsqueeze(0)) / self.std.to(dev).unsqueeze(0).clamp_min(1e-6)

        if self.nDis > 0:
            x_discrete = x.index_select(1, self.discrete_idx.to(dev)).long()
            comb_id = self._encode_discrete_id(x_discrete)
            ids_off = comb_id if comb_id.device == self.offload_device else comb_id.to(self.offload_device, non_blocking=True)
        else:
            ids_off = torch.zeros(B, dtype=torch.long, device=self.offload_device)

        if self.dedup_ids:
            uniq, inv = torch.unique(ids_off, return_inverse=True)
            inv = inv.flatten()
        else:
            uniq, inv = ids_off, None

        if inv is not None and inv.numel() > 0 and inv.max().item() >= uniq.numel():
        # Purpose: build per-batch indexing package used by forward/computeDist.
        # Input:  x: [B, feaLen] on compute device (typically GPU)
        # Output (_BatchIndex):
        #  - x_continue: [B, nCon] on compute device
        #  - ids_off:   [B] on offload_device (table-row id per sample)
        #  - uniq_off:  [U] on offload_device (unique ids within batch)
        #  - inv_off:   [B] on offload_device (batch row -> unique row), or None if dedup disabled
        # Steps:
        #  1) slice+normalize continuous features: x_continue = (x[:, continue_idx] - mu) / std
        #  2) (optional) compute discrete comb_id from x[:, discrete_idx] -> ids_off on offload_device
        #  3) (optional) deduplicate ids_off: uniq_off + inv_off so we only lookup U rows
            raise RuntimeError(_t('terminal_inv_out_of_range_inv_max_p0_uniq_numel_p1_950aa790', p0=f'{inv.max().item()}', p1=f'{uniq.numel()}'))

        return _BatchIndex(x_continue=x_continue, ids_off=ids_off, uniq_off=uniq, inv_off=inv)

    # ------------------------------------------------------------------
    # 3) Table lookups (unique rows only)
    # ------------------------------------------------------------------
    def _lookup_unique_tables(self, uniq_off: torch.Tensor) -> _UniqueTables:
        pos_u = F.embedding(uniq_off, self.pos_weight, sparse=True)
        w_u = F.embedding(uniq_off, self.w_weight, sparse=True)
        vote_u = None
        if self.vote_per_comb:
            vote_u = F.embedding(uniq_off, self.vote_weight, sparse=True)
        return _UniqueTables(pos_u=pos_u, w_u=w_u, vote_u=vote_u)

    def _make_unique_views(self, tables_u: _UniqueTables) -> _UniqueViews:
        U = int(tables_u.pos_u.size(0))
        pos_u_4d = tables_u.pos_u.view(U, self.numCls, self.numLM, self.nCon)

        if self.w_per_feature:
            w_u_4d = tables_u.w_u.view(U, self.numCls, self.numLM, self.nCon)
        else:
            w_u_4d = tables_u.w_u.view(U, self.numCls, self.numLM, 1)

        vote_u_3d = None
        if self.vote_per_comb:
            vote_u_3d = tables_u.vote_u.view(U, self.numCls, self.numLM)

        return _UniqueViews(pos_u_4d=pos_u_4d, w_u_4d=w_u_4d, vote_u_3d=vote_u_3d)

    # ------------------------------------------------------------------
    # 4) Chunk planning
    # ------------------------------------------------------------------
    def _resolve_lm_chunk(self, lm_chunk_size: Optional[int]) -> int:
        if lm_chunk_size is None:
            lm_chunk_size = self.lm_chunk_size
        if lm_chunk_size is None:
            return self.numLM
        lm_chunk_size = int(lm_chunk_size)
        if lm_chunk_size <= 0:
            return self.numLM
        return min(lm_chunk_size, self.numLM)

    def _iter_lm_slices(self, chunkL: int):
        # Purpose: iterate over landmark slices (l0, l1) covering L dimension.
        # Each slice corresponds to one chunk with chunkL = l1-l0 <= configured chunk size.
        # Purpose: resolve effective landmark chunk length along L (=numLM).
        # Returns chunkL in [1, numLM]. Smaller chunk reduces peak intermediates but increases loop overhead/transfers.
        # Purpose: reshape flattened unique-table rows into structured tensors for chunk slicing.
        # Input (flattened, offload_device): pos_u [U, C*L*nCon], w_u [U, C*L*(nCon or 1)], vote_u [U, C*L] (opt)
        # Output (views, no copy): pos_u_4d [U,C,L,nCon], w_u_4d [U,C,L,nCon] or [U,C,L,1], vote_u_3d [U,C,L] (opt)
        # Purpose: lookup big-table rows for UNIQUE ids of this batch (sparse gradients).
        # Input:  uniq_off: [U] on offload_device
        # Output (_UniqueTables) on offload_device:
        #  - pos_u:  [U, C*L*nCon]
        #  - w_u:    [U, C*L*(nCon or 1)]
        #  - vote_u: [U, C*L] (only if vote_per_comb=True)
        # Notes: uses F.embedding(..., sparse=True) so only touched rows receive gradients.
        for l0 in range(0, self.numLM, chunkL):
            yield l0, min(l0 + chunkL, self.numLM)

    # ------------------------------------------------------------------
    # 5) Slice a landmark chunk in UNIQUE space (on offload_device)
    # ------------------------------------------------------------------
    def _slice_unique_chunk_off(
        self,
        views_u: _UniqueViews,
        l0: int,
        l1: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        pos_u_chunk = views_u.pos_u_4d[:, :, l0:l1, :]
        w_u_chunk = views_u.w_u_4d[:, :, l0:l1, :]
        vote_u_chunk = None
        if self.vote_per_comb:
            vote_u_chunk = views_u.vote_u_3d[:, :, l0:l1]
        return pos_u_chunk, w_u_chunk, vote_u_chunk

    # ------------------------------------------------------------------
    # 6) Expand unique->batch
    # ------------------------------------------------------------------
    @staticmethod
    def _expand_by_inv(t_u: torch.Tensor, inv: Optional[torch.Tensor]) -> torch.Tensor:
        if inv is None:
            return t_u
        return t_u.index_select(0, inv)

    # ------------------------------------------------------------------
    # 7) Per-chunk contribution functions (defined once; compile-friendly)
    # ------------------------------------------------------------------
    def _contrib_offload_vote(
        self,
        x_continue: torch.Tensor,
        pos_u_off: torch.Tensor,
        w_u_off: torch.Tensor,
        vote_u_off: torch.Tensor,
        inv_off: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """One landmark-chunk contribution for expand_on='offload' & vote_per_comb=True."""
        dev = x_continue.device
        pos_off = self._expand_by_inv(pos_u_off, inv_off)
        w_off = self._expand_by_inv(w_u_off, inv_off)
        vote_off = self._expand_by_inv(vote_u_off, inv_off)

        pos = pos_off.to(dev, non_blocking=True)
        w = w_off.to(dev, non_blocking=True)
        dist_chunk = _LandmarkKernel.score(x_continue, pos, w, kernel=self.kernel, kernel_kwargs=self.kernel_kwargs, custom_kernel=self.custom_kernel)

        vote = vote_off.to(dev, non_blocking=True)
        return _VoteAggregator.contrib_vote_per_comb(dist_chunk, vote)

    def _contrib_offload_global(
        self,
        x_continue: torch.Tensor,
        pos_u_off: torch.Tensor,
        w_u_off: torch.Tensor,
        inv_off: Optional[torch.Tensor],
        vote_slice: torch.Tensor,
    ) -> torch.Tensor:
        """One landmark-chunk contribution for expand_on='offload' & vote_per_comb=False."""
        dev = x_continue.device
        pos_off = self._expand_by_inv(pos_u_off, inv_off)
        w_off = self._expand_by_inv(w_u_off, inv_off)

        pos = pos_off.to(dev, non_blocking=True)
        w = w_off.to(dev, non_blocking=True)
        dist_chunk = _LandmarkKernel.score(x_continue, pos, w, kernel=self.kernel, kernel_kwargs=self.kernel_kwargs, custom_kernel=self.custom_kernel)

        # vote_slice is expected on compute device (dev)
        return _VoteAggregator.contrib_global_vote(dist_chunk, vote_slice)

    def _contrib_compute_vote(
        self,
        x_continue: torch.Tensor,
        pos_u_off: torch.Tensor,
        w_u_off: torch.Tensor,
        vote_u_off: torch.Tensor,
        inv_dev: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """One landmark-chunk contribution for expand_on='compute' & vote_per_comb=True."""
        dev = x_continue.device
        pos_u = pos_u_off.to(dev, non_blocking=True)
        w_u = w_u_off.to(dev, non_blocking=True)
        vote_u = vote_u_off.to(dev, non_blocking=True)

        pos = self._expand_by_inv(pos_u, inv_dev)
        w = self._expand_by_inv(w_u, inv_dev)
        vote = self._expand_by_inv(vote_u, inv_dev)

        dist_chunk = _LandmarkKernel.score(x_continue, pos, w, kernel=self.kernel, kernel_kwargs=self.kernel_kwargs, custom_kernel=self.custom_kernel)
        return _VoteAggregator.contrib_vote_per_comb(dist_chunk, vote)

    def _contrib_compute_global(
        self,
        x_continue: torch.Tensor,
        pos_u_off: torch.Tensor,
        w_u_off: torch.Tensor,
        inv_dev: Optional[torch.Tensor],
        vote_slice: torch.Tensor,
    ) -> torch.Tensor:
        """One landmark-chunk contribution for expand_on='compute' & vote_per_comb=False."""
        dev = x_continue.device
        pos_u = pos_u_off.to(dev, non_blocking=True)
        w_u = w_u_off.to(dev, non_blocking=True)

        pos = self._expand_by_inv(pos_u, inv_dev)
        w = self._expand_by_inv(w_u, inv_dev)

        dist_chunk = _LandmarkKernel.score(x_continue, pos, w, kernel=self.kernel, kernel_kwargs=self.kernel_kwargs, custom_kernel=self.custom_kernel)
        return _VoteAggregator.contrib_global_vote(dist_chunk, vote_slice)

    # ------------------------------------------------------------------
    # 8) Main reduction: kernel + aggregation (with optional checkpointing)
    # ------------------------------------------------------------------
    def _reduce_logits(
        self,
        batch: _BatchIndex,
        tables_u: _UniqueTables,
        lm_chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        dev = batch.x_continue.device
        B = batch.x_continue.size(0)

        chunkL = self._resolve_lm_chunk(lm_chunk_size)
        views_u = self._make_unique_views(tables_u)

        logits = torch.zeros(B, self.numCls, device=dev, dtype=torch.float32)

        # If we expand on compute device, prepare inv on compute device once
        inv_dev = None
        if self.expand_on == "compute" and batch.inv_off is not None:
            inv_dev = batch.inv_off if batch.inv_off.device == dev else batch.inv_off.to(dev, non_blocking=True)

        # For global vote, prepare relu(voteWeight) once on compute device
        voteW_relu = None
        if not self.vote_per_comb:
            voteW_relu = self.voteWeight.relu()
            if voteW_relu.device != dev:
                voteW_relu = voteW_relu.to(dev)

        # only checkpoint during training
        do_ckpt = self.checkpoint_chunks and self.training

        for l0, l1 in self._iter_lm_slices(chunkL):
        # Purpose: main reduction from tables to logits (avoids materializing full dist[B,C,L]).
        # Output: logits [B,C] on compute device.
        # Per landmark chunk: slice unique tables -> expand (offload/compute) -> kernel dist_chunk [B,C,chunkL] -> aggregate -> accumulate.
        # If checkpoint_chunks and training: wrap per-chunk fn with torch.utils.checkpoint (recompute in backward).
        # Purpose: compute one chunk's logits contribution for expand_on='compute' & global voteWeight.
        # Purpose: compute one chunk's logits contribution for expand_on='compute' & vote_per_comb=True.
        # Key idea: transfer UNIQUE chunk [U,...] to compute device, then expand to [B,...] on compute device.
        # Reduces transfer volume when U << B.
        # Purpose: compute one chunk's logits contribution for expand_on='offload' & global voteWeight.
        # vote_slice is [C,chunkL] on compute device (typically already relu'ed upstream).
        # Purpose: compute one chunk's logits contribution for expand_on='offload' & vote_per_comb=True.
        # offload_device shapes: pos_u_off [U,C,chunkL,nCon], w_u_off [U,C,chunkL,nCon/1], vote_u_off [U,C,chunkL], inv_off [B]/None
        # Steps: expand on offload -> transfer to compute -> dist_chunk [B,C,chunkL] -> contrib [B,C]
        # Purpose: expand UNIQUE-space tensor to BATCH-space using inv indices.
        # Input:  t_u [U,...], inv [B] (batch row -> unique row)
        # Output: t_b [B,...] where t_b[b] = t_u[inv[b]]. If inv is None, returns t_u.
        # Purpose: slice one landmark chunk in UNIQUE space on offload_device (view-only).
        # Inputs: pos_u_4d [U,C,L,nCon], w_u_4d [U,C,L,nCon/1], vote_u_3d [U,C,L] (opt)
        # Output: pos_u_chunk [U,C,chunkL,nCon], w_u_chunk [U,C,chunkL,nCon/1], vote_u_chunk [U,C,chunkL] (opt)
            pos_u_off, w_u_off, vote_u_off = self._slice_unique_chunk_off(views_u, l0, l1)

            if self.expand_on == "offload":
                if self.vote_per_comb:
                    fn = self._contrib_offload_vote
                    args = (batch.x_continue, pos_u_off, w_u_off, vote_u_off, batch.inv_off)
                else:
                    fn = self._contrib_offload_global
                    vote_slice = voteW_relu[:, l0:l1]
                    args = (batch.x_continue, pos_u_off, w_u_off, batch.inv_off, vote_slice)
            else:
                if self.vote_per_comb:
                    fn = self._contrib_compute_vote
                    args = (batch.x_continue, pos_u_off, w_u_off, vote_u_off, inv_dev)
                else:
                    fn = self._contrib_compute_global
                    vote_slice = voteW_relu[:, l0:l1]
                    args = (batch.x_continue, pos_u_off, w_u_off, inv_dev, vote_slice)

            # run chunk (optionally checkpointed)
            if do_ckpt:
                contrib = _checkpoint(fn, *args, use_reentrant=False)
            else:
                contrib = fn(*args)

            logits = logits + contrib

        return logits

    # ------------------------------------------------------------------
    # 8) Dist materialization (compatibility / analysis)
    # ------------------------------------------------------------------
    def _materialize_dist(
        self,
        batch: _BatchIndex,
        tables_u: _UniqueTables,
        lm_chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        dev = batch.x_continue.device
        B = batch.x_continue.size(0)

        chunkL = self._resolve_lm_chunk(lm_chunk_size)
        views_u = self._make_unique_views(tables_u)

        dist_full = torch.empty(B, self.numCls, self.numLM, device=dev, dtype=torch.float32)

        inv_dev = None
        if self.expand_on == "compute" and batch.inv_off is not None:
            inv_dev = batch.inv_off if batch.inv_off.device == dev else batch.inv_off.to(dev, non_blocking=True)

        for l0, l1 in self._iter_lm_slices(chunkL):
        # Purpose: materialize full dist tensor for analysis/debugging (NOT used by forward).
        # Output: dist_full [B,C,L] on compute device. Warning: can be huge.
            pos_u_off, w_u_off, _ = self._slice_unique_chunk_off(views_u, l0, l1)

            if self.expand_on == "offload":
                pos_off = self._expand_by_inv(pos_u_off, batch.inv_off)
                w_off = self._expand_by_inv(w_u_off, batch.inv_off)
                pos = pos_off.to(dev, non_blocking=True)
                w = w_off.to(dev, non_blocking=True)
            else:
                pos_u = pos_u_off.to(dev, non_blocking=True)
                w_u = w_u_off.to(dev, non_blocking=True)
                pos = self._expand_by_inv(pos_u, inv_dev)
                w = self._expand_by_inv(w_u, inv_dev)

            dist_full[:, :, l0:l1] = _LandmarkKernel.score(batch.x_continue, pos, w, kernel=self.kernel, kernel_kwargs=self.kernel_kwargs, custom_kernel=self.custom_kernel)

        return dist_full

    # ------------------------------------------------------------------
    # 9) ElasticNet (hit-only)
    # ------------------------------------------------------------------
    def _elastic_net_loss_off(self, tables_u: _UniqueTables) -> torch.Tensor:
        need_reg = (self.elastic_pos_lam > 0.0) or (self.elastic_w_lam > 0.0) or (
            self.vote_per_comb and self.elastic_vote_lam > 0.0
        )
        if not need_reg:
            return torch.zeros((), device=self.offload_device, dtype=self.dtype)

        reg = torch.zeros((), device=self.offload_device, dtype=self.dtype)
        reg = reg + _ElasticNet.on_tensor(tables_u.pos_u, self.elastic_pos_lam, self.elastic_pos_alpha)
        reg = reg + _ElasticNet.on_tensor(tables_u.w_u, self.elastic_w_lam, self.elastic_w_alpha)
        if self.vote_per_comb and self.elastic_vote_lam > 0.0:
            reg = reg + _ElasticNet.on_tensor(tables_u.vote_u, self.elastic_vote_lam, self.elastic_vote_alpha)
        return reg

    # ==================================================================
    # Public model interface
    # ==================================================================

    def computeDist(self, x: torch.Tensor, return_aux: bool = False):
        # Public helper: compute full dist[B,C,L] and ids_off for a batch.
        # Note: forward() does NOT call computeDist(); forward computes logits directly.
        # Purpose: hit-only ElasticNet regularization on UNIQUE rows (offload_device).
        # Returns scalar reg loss on offload_device; caller moves it to compute device.
        batch = self._make_batch_index(x)
        tables_u = self._lookup_unique_tables(batch.uniq_off)

        # Historical API name is "dist", but after kernel unification this tensor is
        # better understood as score/affinity: [B,C,L], higher is better.
        dist = self._materialize_dist(batch, tables_u, lm_chunk_size=None)

        if not return_aux:
            return dist, batch.ids_off

        aux = {
            "ids_off": batch.ids_off,
            "uniq_off": batch.uniq_off,
            "inv": batch.inv_off,
            "pos_u_off": tables_u.pos_u,
            "w_u_off": tables_u.w_u,
        }
        return dist, batch.ids_off, aux

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        return_details: bool = False,
        lm_chunk_size: Optional[int] = None,
    ):
        # Public forward: compute loss and logits (and optional details).
        # Pipeline: batch index -> unique lookup -> reduce logits -> CE -> add ElasticNet.
        batch = self._make_batch_index(x)
        tables_u = self._lookup_unique_tables(batch.uniq_off)

        logits = self._reduce_logits(batch, tables_u, lm_chunk_size=lm_chunk_size)

        loss_ce = self.loss(logits, y)

        loss_reg_off = self._elastic_net_loss_off(tables_u)
        loss = loss_ce + loss_reg_off.to(x.device)

        if not return_details:
            return loss, logits.detach()

        details = {
            "loss_ce": loss_ce.detach(),
            "loss_reg": loss_reg_off.detach().to(x.device),
            "uniq_count": torch.tensor(int(batch.uniq_off.numel()), device=x.device),
            "lm_chunk_size": torch.tensor(int(self._resolve_lm_chunk(lm_chunk_size)), device=x.device),
            "offload_device": str(self.offload_device),
            "expand_on": self.expand_on,
            "checkpoint_chunks": bool(self.checkpoint_chunks),
        }
        return loss, logits.detach(), details


# =====================================================================
# Dense line (simple / compile-friendlier)
# =====================================================================

class ClsModelLandMarkDense(nn.Module):
    """Dense LandMark line.

    This class is the "simple" companion of `ClsModelLandMarkSparseOffload`:
    - no sparse embedding lookup
    - no offload device management
    - no dedup / expand_on / chunk / checkpoint
    - whole-table parameters live on the module device

    It still keeps:
    - the same mixed-radix discrete id encoding
    - the same unified scoring kernel (`_LandmarkKernel.score`)
    - the same two vote modes (`vote_per_comb` / global `voteWeight`)
    - the same elastic-net hyperparameters
    - the same unified kernel interface (`kernel`, `kernel_kwargs`, `custom_kernel`)
    - the same backward-compatible `rbf_z_cap` shortcut

    Parameter layout
    ----------------
    pos_weight : [nComb, C, L, nCon]
    w_weight   : [nComb, C, L, nCon]  if w_per_feature=True
                 [nComb, C, L, 1]     otherwise
    vote_weight: [nComb, C, L]        if vote_per_comb=True
    voteWeight : [C, L]               if vote_per_comb=False
    """

    def __init__(
        self,
        feaLen,
        numCls,
        discreteNumList,
        numLM=32,
        discreteMask=None,
        continueMask=None,
        updateMu=True,
        updateStd=False,
        w_per_feature=True,
        vote_per_comb=False,
        dtype=torch.float32,
        elastic_global_lam=0.0,
        elastic_global_alpha=0.5,
        elastic_pos_lam=None,
        elastic_pos_alpha=None,
        elastic_w_lam=None,
        elastic_w_alpha=None,
        elastic_vote_lam=None,
        elastic_vote_alpha=None,

        # Unified scoring kernel. The default uses an RBF-like scoring kernel.
        kernel: str = "rbf",
        kernel_kwargs: dict | None = None,
        custom_kernel=None,

        # Shortcut for kernel_kwargs["z_cap"].
        rbf_z_cap: float | None = None,
    ):
        super().__init__()

        self.numCls = int(numCls)
        self.numLM = int(numLM)
        self.discreteNumList = list(map(int, discreteNumList))
        self.w_per_feature = bool(w_per_feature)
        self.vote_per_comb = bool(vote_per_comb)
        self.dtype = dtype

        # Unified scoring kernel config. Keep rbf_z_cap as a shortcut.
        self.kernel = str(kernel).lower().strip()
        self.kernel_kwargs = {} if kernel_kwargs is None else dict(kernel_kwargs)
        if rbf_z_cap is not None and "z_cap" not in self.kernel_kwargs:
            self.kernel_kwargs["z_cap"] = rbf_z_cap
        self.custom_kernel = custom_kernel
        self.rbf_z_cap = self.kernel_kwargs.get("z_cap", None)

        self.elastic_pos_lam = float(elastic_global_lam if elastic_pos_lam is None else elastic_pos_lam)
        self.elastic_pos_alpha = float(elastic_global_alpha if elastic_pos_alpha is None else elastic_pos_alpha)
        self.elastic_w_lam = float(elastic_global_lam if elastic_w_lam is None else elastic_w_lam)
        self.elastic_w_alpha = float(elastic_global_alpha if elastic_w_alpha is None else elastic_w_alpha)
        self.elastic_vote_lam = float(elastic_global_lam if elastic_vote_lam is None else elastic_vote_lam)
        self.elastic_vote_alpha = float(elastic_global_alpha if elastic_vote_alpha is None else elastic_vote_alpha)

        # --------------------------------------------------------------
        # 1) masks -> index list
        # --------------------------------------------------------------
        def _to_index(x, name: str):
            if x is None:
                return None
            x = torch.as_tensor(x)
            if x.dtype == torch.bool:
                return x.nonzero(as_tuple=False).flatten().long()
            return x.long().flatten()

        disc_idx = _to_index(discreteMask, 'discreteMask')
        cont_idx = _to_index(continueMask, 'continueMask')
        if disc_idx is None and cont_idx is None:
            raise ValueError(_t('model_discrete_masks_required'))

        all_idx = torch.arange(feaLen, dtype=torch.long)
        if disc_idx is None:
            mask = torch.ones(feaLen, dtype=torch.bool)
            mask[cont_idx] = False
            disc_idx = all_idx[mask]
        if cont_idx is None:
            mask = torch.ones(feaLen, dtype=torch.bool)
            mask[disc_idx] = False
            cont_idx = all_idx[mask]

        self.register_buffer('discrete_idx', disc_idx, persistent=True)
        self.register_buffer('continue_idx', cont_idx, persistent=True)

        self.nCon = int(self.continue_idx.numel())
        self.nDis = int(self.discrete_idx.numel())
        if self.nDis != len(self.discreteNumList):
            raise ValueError(_t('model_discrete_feature_count_mismatch', features=self.nDis, values=len(self.discreteNumList)))

        # --------------------------------------------------------------
        # 2) normalization params
        # --------------------------------------------------------------
        self.mu = nn.Parameter(torch.zeros(self.nCon, dtype=torch.float32), requires_grad=updateMu)
        self.std = nn.Parameter(torch.ones(self.nCon, dtype=torch.float32), requires_grad=updateStd)

        # --------------------------------------------------------------
        # 3) mixed-radix encoding buffers
        # --------------------------------------------------------------
        if self.nDis > 0:
            sizes = torch.tensor(self.discreteNumList, dtype=torch.long)
            strides = torch.ones_like(sizes)
            prod = 1
            for i in range(self.nDis - 1, -1, -1):
                strides[i] = prod
                prod *= int(sizes[i])
            self.register_buffer('disc_sizes', sizes, persistent=True)
            self.register_buffer('disc_strides', strides, persistent=True)
            self.nComb = int(prod)
        else:
            self.register_buffer('disc_sizes', torch.empty(0, dtype=torch.long), persistent=True)
            self.register_buffer('disc_strides', torch.empty(0, dtype=torch.long), persistent=True)
            self.nComb = 1

        # --------------------------------------------------------------
        # 4) dense parameters (whole tensors, no sparse/offload logic)
        # --------------------------------------------------------------
        self.pos_weight = nn.Parameter(
            torch.randn(self.nComb, self.numCls, self.numLM, self.nCon, dtype=self.dtype)
        )

        if self.w_per_feature:
            self.w_weight = nn.Parameter(
                torch.ones(self.nComb, self.numCls, self.numLM, self.nCon, dtype=self.dtype) * 1e-3
            )
        else:
            self.w_weight = nn.Parameter(
                torch.ones(self.nComb, self.numCls, self.numLM, 1, dtype=self.dtype) * 1e-3
            )

        if self.vote_per_comb:
            self.vote_weight = nn.Parameter(
                torch.ones(self.nComb, self.numCls, self.numLM, dtype=self.dtype) * 1.0
            )
        else:
            self.voteWeight = nn.Parameter(torch.ones(self.numCls, self.numLM, dtype=torch.float32) * 1.0)

        self.loss = nn.CrossEntropyLoss(label_smoothing=0.1, reduction='sum')

    @torch.no_grad()
    def normByTrainData(self, x: torch.Tensor):
        """Estimate `mu` and `std` from a batch of training data."""
        x_continue = x.index_select(1, self.continue_idx.to(x.device)).float()
        mu = x_continue.mean(dim=0).to(self.mu.device)
        std = x_continue.std(dim=0).to(self.std.device).clamp_min(1e-6)
        self.mu.data.copy_(mu)
        self.std.data.copy_(std)

    def _encode_discrete_id(self, x_discrete_long: torch.Tensor) -> torch.Tensor:
        """Encode discrete columns into one combination id: [B, nDis] -> [B]."""
        if x_discrete_long.numel() == 0:
            return torch.zeros(x_discrete_long.size(0), dtype=torch.long, device=x_discrete_long.device)

        sizes = self.disc_sizes.to(x_discrete_long.device)
        if torch.any(x_discrete_long < 0) or torch.any(x_discrete_long >= sizes.unsqueeze(0)):
            raise ValueError(_t('model_discrete_value_out_of_range'))

        strides = self.disc_strides.to(x_discrete_long.device)
        return (x_discrete_long * strides.unsqueeze(0)).sum(dim=-1)

    def _make_dense_index(self, x: torch.Tensor):
        """Prepare continuous features and dense ids on the compute device.

        Input
        -----
        x : [B, feaLen]

        Output
        ------
        x_continue : [B, nCon]
        ids        : [B]
        """
        dev = x.device
        B = x.size(0)

        x_continue = x.index_select(1, self.continue_idx.to(dev)).float()
        x_continue = (x_continue - self.mu.to(dev).unsqueeze(0)) / self.std.to(dev).unsqueeze(0).clamp_min(1e-6)

        if self.nDis > 0:
            x_discrete = x.index_select(1, self.discrete_idx.to(dev)).long()   # [B, nDis]
            ids = self._encode_discrete_id(x_discrete)                          # [B]
        else:
            ids = torch.zeros(B, dtype=torch.long, device=dev)

        return x_continue, ids

    def _elastic_net_loss(self, ids: torch.Tensor) -> torch.Tensor:
        """Hit-only elastic net on the unique rows touched by this batch.

        Even in the dense line we keep the same semantics as sparse line:
        regularize only the rows actually touched by the current batch.
        """
        need_reg = (self.elastic_pos_lam > 0.0) or (self.elastic_w_lam > 0.0) or (
            self.vote_per_comb and self.elastic_vote_lam > 0.0
        )
        if not need_reg:
            return torch.zeros((), device=ids.device, dtype=self.pos_weight.dtype)

        uniq = torch.unique(ids)
        reg = torch.zeros((), device=ids.device, dtype=self.pos_weight.dtype)
        reg = reg + _ElasticNet.on_tensor(self.pos_weight.index_select(0, uniq), self.elastic_pos_lam, self.elastic_pos_alpha)
        reg = reg + _ElasticNet.on_tensor(self.w_weight.index_select(0, uniq), self.elastic_w_lam, self.elastic_w_alpha)
        if self.vote_per_comb and self.elastic_vote_lam > 0.0:
            reg = reg + _ElasticNet.on_tensor(self.vote_weight.index_select(0, uniq), self.elastic_vote_lam, self.elastic_vote_alpha)
        return reg

    def computeDist(self, x: torch.Tensor, return_aux: bool = False):
        """Compute the full dist tensor in the dense line.

        Returns
        -------
        dist : [B, C, L]
        ids  : [B]
        """
        x_continue, ids = self._make_dense_index(x)

        # Gather the whole parameter blocks for this batch.
        # pos: [B, C, L, nCon]
        # w  : [B, C, L, nCon] or [B, C, L, 1]
        pos = self.pos_weight.index_select(0, ids)
        w = self.w_weight.index_select(0, ids)

        dist = _LandmarkKernel.score(x_continue, pos, w, kernel=self.kernel, kernel_kwargs=self.kernel_kwargs, custom_kernel=self.custom_kernel)  # [B, C, L]

        if not return_aux:
            return dist, ids

        aux = {
            'ids': ids,
            'pos': pos,
            'w': w,
        }
        return dist, ids, aux

    def forward(self, x: torch.Tensor, y: torch.Tensor, return_details: bool = False):
        """Dense forward: whole-parameter path without sparse/offload/chunk logic.

        Pipeline
        --------
        1) x -> x_continue [B, nCon], ids [B]
        2) pos = pos_weight[ids] -> [B, C, L, nCon]
        3) w   = w_weight[ids]   -> [B, C, L, nCon/1]
        4) dist = _LandmarkKernel.score(...) -> [B, C, L]
        5) vote aggregation -> logits [B, C]
        6) CE loss + hit-only elastic net
        """
        x_continue, ids = self._make_dense_index(x)

        pos = self.pos_weight.index_select(0, ids)   # [B, C, L, nCon]
        w = self.w_weight.index_select(0, ids)       # [B, C, L, nCon] or [B, C, L, 1]
        dist = _LandmarkKernel.score(x_continue, pos, w, kernel=self.kernel, kernel_kwargs=self.kernel_kwargs, custom_kernel=self.custom_kernel)   # [B, C, L]

        if self.vote_per_comb:
            vote = self.vote_weight.index_select(0, ids)                     # [B, C, L]
            logits = _VoteAggregator.contrib_vote_per_comb(dist, vote)       # [B, C]
        else:
            logits = _VoteAggregator.contrib_global_vote(dist, self.voteWeight)  # [B, C]

        loss_ce = self.loss(logits, y)
        loss_reg = self._elastic_net_loss(ids)
        loss = loss_ce + loss_reg

        if not return_details:
            return loss, logits.detach()

        details = {
            'loss_ce': loss_ce.detach(),
            'loss_reg': loss_reg.detach(),
            'uniq_count': torch.tensor(int(torch.unique(ids).numel()), device=x.device),
            'line': 'dense',
        }
        return loss, logits.detach(), details
