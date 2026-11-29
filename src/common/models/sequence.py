#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sequence, spatial and hierarchical Landmark classification models.

Regard the landmark as a signal extractor layer for high-dimensional data:
1. B x F raw float feature matrix, optionally lifted to B x F x D
2. B x L x D NLP-like sequence representation
3. B x F x D encoded tabular / patch / segment representation
4. B x C x H x W image-like feature map

The module provides a 3D core, a 4D spatial wrapper and hierarchical CNN/Attention Landmark classifiers.
CNN/attention backbones only produce a list of B x L_i x lmDim feature tensors.
LandMark heads then convert each scale/layer into class evidence.

Main idea:
    x:        B x L x D
    LMs:      M x D
    dist:     B x L x M       # landmark response / similarity score
    response: B x L x M       # after actFunc / selector
    pooled:   B x M           # response summarized over L
    out:      B x dimOut      # pooled output
    reassign: B x L x dimOut  # token-wise reassignment output, optional

Most built-in kernels return an affinity-like score named `dist`:
    higher is better, best ~= 1, worst ~= 0
except dot/scaled_dot, which is logit-like and usually should be used with
softmax or topk_softmax.

Evidence aggregation note:
    readout='reassign' returns local evidence B x sum(L_i) x numCls.
    If scaleBalanced=True, logits are computed by first reducing each scale
    independently and then reducing across scales, so high-resolution stages
    do not dominate only because they have more tokens/patches.
    If scaleBalanced=False, all local evidence positions are reduced together.

Default kernel note:
    3D layer defaults to dot, which is common for sequence/NLP-like data.
    4D wrapper defaults to cosine, which is often more convenient for image
    feature maps. BF raw-feature input is lifted to BFD and defaults to rbf
    in the hierarchical CNN/attention classifiers unless kernel is specified.

Input encoding and backbone options:
    - BF -> BFD lifting: monotonic float encoder, linear_reshape, or custom.
    - Positional encoding: none, sinusoidal, learnable, or custom.
      CNN defaults to no positional encoding; attention defaults to sinusoidal.
    - Attention keeps PyTorch TransformerEncoderLayer and exposes normFirst
      for pre-norm/post-norm compatibility instead of reimplementing FFN.
    - Attention inputFormat='BCHW' uses a minimal unfold+linear patch embedding
      path before the stacked Transformer layers.
"""

from common.cli_help import t as _t
from typing import Callable, Optional
import math

import torch
from torch import nn
import torch.nn.functional as F


class FeatureLift(nn.Module):
    """Lift raw BF numeric features to B x F x D token representation.

    This small wrapper is intended for continuous / float feature matrices.
    It does not implement categorical embedding or mixed discrete-continuous
    feature handling; those belong to a heavier tabular pipeline.

    Parameters
    ----------
    feaLen : int
        Number of raw features F in input x: B x F.
    liftDim : int
        Per-feature embedding dimension D after lifting.
    liftType : {'monotonic', 'linear_reshape', 'custom'}
        'monotonic': each feature value is encoded independently as
            x[b,f] * softplus(scale[f,d]) + bias[f,d].
            This is monotonic in the original float value for every feature
            and embedding dimension.
        'linear_reshape': one Linear(F -> F*D), then reshape to B x F x D.
            This is more flexible but mixes features and is not monotonic.
        'custom': customLift(x) must return B x F x D.
    customLift : callable or nn.Module or None
        User-defined lift function for liftType='custom'.
    """

    def __init__(self, feaLen, liftDim, liftType="monotonic", customLift: Optional[Callable] = None):
        super().__init__()
        self.feaLen = int(feaLen)
        self.liftDim = int(liftDim)
        self.liftType = str(liftType).lower().strip()
        self.customLift = customLift

        if self.feaLen <= 0 or self.liftDim <= 0:
            raise ValueError(_t('terminal_fealen_and_liftdim_should_be_positive_d473ade1'))

        if self.liftType in {"monotonic", "mono", "float"}:
            # positive scale keeps each encoded dimension monotonic to x[:, f].
            self.scaleRaw = nn.Parameter(torch.zeros(self.feaLen, self.liftDim), requires_grad=True)
            self.bias = nn.Parameter(torch.zeros(self.feaLen, self.liftDim), requires_grad=True)
            self.linear = None

        elif self.liftType in {"linear", "linear_reshape", "fc"}:
            self.linear = nn.Linear(self.feaLen, self.feaLen * self.liftDim)
            self.scaleRaw = None
            self.bias = None

        elif self.liftType == "custom":
            if customLift is None:
                raise ValueError(_t('terminal_lifttype_custom_requires_customlift_e191e87c'))
            self.linear = None
            self.scaleRaw = None
            self.bias = None

        else:
            raise ValueError(_t('terminal_lifttype_should_be_monotonic_linear_reshape_or_custom_cd12a2df'))

    def forward(self, x):
        # x: B x F
        if x.dim() != 2:
            raise ValueError(_t('terminal_bf_lift_expects_x_b_x_f_got_shape_p0_0059399f', p0=f'{tuple(x.shape)}'))
        if x.size(1) != self.feaLen:
            raise ValueError(_t('terminal_x_size_1_should_be_fealen_p0_got_p1_9d2c3515', p0=f'{self.feaLen}', p1=f'{x.size(1)}'))

        if self.liftType in {"monotonic", "mono", "float"}:
            scale = F.softplus(self.scaleRaw) + 1e-8              # F x D
            return x.unsqueeze(-1) * scale.unsqueeze(0) + self.bias.unsqueeze(0)

        if self.liftType in {"linear", "linear_reshape", "fc"}:
            z = self.linear(x)                                   # B x (F*D)
            return z.view(x.size(0), self.feaLen, self.liftDim)   # B x F x D

        # customLift should return B x F x D.
        z = self.customLift(x)
        if z.shape != (x.size(0), self.feaLen, self.liftDim):
            raise ValueError(
                _t('terminal_customlift_must_return_b_x_f_x_d_p0_got_shape_p1_4ad8efd3', p0=f'{(x.size(0), self.feaLen, self.liftDim)}', p1=f'{tuple(z.shape)}')
            )
        return z


class PositionalEncoding(nn.Module):
    """Add positional encoding to B x L x D tensors.

    Supported modes
    ---------------
    none:
        Return x unchanged. This is the default for CNN processing.
    sinusoidal:
        Classic fixed sine/cosine encoding. It is stored as a buffer and is
        friendly to torch.compile because no positional table is created in
        forward. This is the default for attention processing.
    learnable:
        Trainable absolute position embedding with fixed maxLen.
    custom:
        customPosEnc(x, mask=None) should return an additive positional tensor
        with shape B x L x D or 1 x L x D. Custom implementations are allowed,
        but torch.compile compatibility then depends on the custom code.

    If sequence length L is larger than maxLen, this module raises an error.
    """

    def __init__(self, dim, posEncType="none", maxLen=None, customPosEnc: Optional[Callable] = None):
        super().__init__()
        self.dim = int(dim)
        self.posEncType = "none" if posEncType is None else str(posEncType).lower().strip()
        self.maxLen = None if maxLen is None else int(maxLen)
        self.customPosEnc = customPosEnc

        if self.posEncType in {"none", "identity", "no"}:
            self.register_buffer("posTable", torch.empty(0), persistent=False)
            self.posEmb = None
            return

        if self.posEncType in {"sin", "sine", "sinusoidal", "classic"}:
            if self.maxLen is None:
                raise ValueError(_t('terminal_sinusoidal_positional_encoding_requires_maxlen_4df83261'))
            pe = torch.zeros(self.maxLen, self.dim, dtype=torch.float32)
            position = torch.arange(0, self.maxLen, dtype=torch.float32).unsqueeze(1)
            divTerm = torch.exp(torch.arange(0, self.dim, 2, dtype=torch.float32) * (-math.log(10000.0) / self.dim))
            pe[:, 0::2] = torch.sin(position * divTerm)
            if self.dim > 1:
                pe[:, 1::2] = torch.cos(position * divTerm[: pe[:, 1::2].size(1)])
            self.register_buffer("posTable", pe.unsqueeze(0), persistent=True)  # 1 x maxLen x D
            self.posEmb = None
            return

        if self.posEncType in {"learnable", "trainable", "param"}:
            if self.maxLen is None:
                raise ValueError(_t('terminal_learnable_positional_encoding_requires_maxlen_d9a6f9ce'))
            self.posEmb = nn.Parameter(torch.zeros(1, self.maxLen, self.dim), requires_grad=True)
            nn.init.normal_(self.posEmb, std=0.02)
            self.register_buffer("posTable", torch.empty(0), persistent=False)
            return

        if self.posEncType == "custom":
            if customPosEnc is None:
                raise ValueError(_t('terminal_posenctype_custom_requires_customposenc_6e0ccf73'))
            self.register_buffer("posTable", torch.empty(0), persistent=False)
            self.posEmb = None
            return

        raise ValueError(_t('terminal_posenctype_should_be_none_sinusoidal_learnable_or_custom_fb37b4a5'))

    def forward(self, x, mask=None):
        # x: B x L x D
        if self.posEncType in {"none", "identity", "no"}:
            return x
        if x.dim() != 3 or x.size(-1) != self.dim:
            raise ValueError(_t('terminal_positional_encoding_expects_b_x_l_x_d_with_d_p0_got_p1_05420e52', p0=f'{self.dim}', p1=f'{tuple(x.shape)}'))

        L = int(x.size(1))
        if self.maxLen is not None and L > self.maxLen:
            raise ValueError(_t('terminal_input_length_l_p0_exceeds_positional_maxlen_p1_001141ca', p0=f'{L}', p1=f'{self.maxLen}'))

        if self.posEncType in {"sin", "sine", "sinusoidal", "classic"}:
            return x + self.posTable[:, :L, :].to(dtype=x.dtype, device=x.device)

        if self.posEncType in {"learnable", "trainable", "param"}:
            return x + self.posEmb[:, :L, :].to(dtype=x.dtype, device=x.device)

        # custom positional encoding returns an additive positional tensor.
        try:
            pos = self.customPosEnc(x, mask=mask)
        except TypeError:
            pos = self.customPosEnc(x)
        if pos.dim() != 3 or pos.size(1) != L or pos.size(2) != self.dim:
            raise ValueError(_t('terminal_customposenc_should_return_b_x_l_x_d_or_1_x_l_x_d_a209cdeb'))
        if pos.size(0) not in {1, x.size(0)}:
            raise ValueError(_t('terminal_customposenc_batch_dimension_should_be_1_or_b_bd57fd48'))
        return x + pos.to(dtype=x.dtype, device=x.device)


class LandMarkLayer3D(nn.Module):
    """3D LandMark signal extractor for B x L x D tensors.

    This is the core layer used by the wrappers and classifiers in this file.
    It compares every token/position with M learnable landmarks and produces
    a response tensor with shape B x L x M. The response can then be pooled
    into B x M for classification, or reassigned into B x L x dimOut for
    token-/patch-level evidence.

    Parameters
    ----------
    dimMid : int
        Input feature dimension D. The input x must have shape B x L x dimMid.
    LMNum : int
        Number of learnable landmarks M.
    dimOut : int
        Output dimension. For classifiers this is usually numCls. For hidden
        reassignment it can also be a hidden dimension.
    kernel : str
        Similarity/distance function. Supported: 'rbf', 'l2', 'cosine',
        'dot', 'poly', and 'custom'. Built-in kernels except dot are
        affinity-like; dot is logit-like and is usually paired with softmax.
    actFunc : str or callable
        Response activation/selector after dist is computed. Common choices:
        'identity', 'softmax', 'topk_softmax'.
    actDim : {'LM', 'L'}
        Dimension used by softmax/topk. 'LM' means each token selects landmarks;
        'L' means each landmark selects tokens.
    pool : {'mean', 'sum', 'max'}
        How to summarize response over L in the default pooled output path.
    topK : int or None
        Number of entries kept when actFunc is topk/topk_softmax.
    useW, wPerFeature, wInit :
        Optional positive landmark bandwidth/feature-weight parameters.
    kernelPara : dict or None
        Extra kernel parameters, such as z_cap, degree, gamma, coef0, dot_scale.
    customKernel : callable or None
        Custom function customKernel(x, LMs, W, **kernelPara) -> B x L x M.
    dropout : float
        Dropout applied to response.
    """

    def __init__(
        self,
        dimMid,
        LMNum,
        dimOut,
        kernel=None,
        actFunc="identity",
        actDim="LM",
        pool="mean",
        topK=None,
        useW=True,
        wPerFeature=True,
        wInit=1.0,
        kernelPara=None,
        customKernel: Optional[Callable] = None,
        dropout=0.0,
        eps=1e-8,
        scoreImpl="broadcast",
    ):
        super().__init__()

        self.dimMid = int(dimMid)
        self.LMNum = int(LMNum)
        self.dimOut = int(dimOut)
        self.scoreImpl = str(scoreImpl).lower().strip()
        if self.scoreImpl not in {"broadcast", "matmul"}:
            raise ValueError(_t('terminal_scoreimpl_should_be_broadcast_or_matmul_5e7a1c2d'))

        if kernel is None:
            # 3D sequence/token layer defaults to dot-product scoring.
            kernel = "dot"
        self.kernel = str(kernel).lower().strip()
        self.actFunc = actFunc
        self.actDim = actDim
        self.pool = str(pool).lower().strip()
        self.topK = None if topK is None else int(topK)
        self.useW = bool(useW)
        self.wPerFeature = bool(wPerFeature)
        self.kernelPara = {} if kernelPara is None else dict(kernelPara)
        self.customKernel = customKernel
        self.eps = float(eps)

        # LMs: landmark prototypes, M x D
        self.LMs = nn.Parameter(torch.randn([self.LMNum, self.dimMid]), requires_grad=True)

        # transferPara:
        # 1) pooled path:     pooled B x M   -> out      B x dimOut
        # 2) reassignment:    response BxLxM -> reassign B x L x dimOut
        self.transferPara = nn.Parameter(torch.randn([self.LMNum, self.dimOut]), requires_grad=True)

        # LMWRaw: optional positive feature weight / bandwidth parameter
        # If wPerFeature=True:  M x D, each landmark has feature-wise weights
        # If wPerFeature=False: M x 1, each landmark has one scalar weight
        if self.useW:
            w_shape = [self.LMNum, self.dimMid] if self.wPerFeature else [self.LMNum, 1]
            raw_init = self._inverseSoftplus(float(wInit))
            self.LMWRaw = nn.Parameter(torch.ones(w_shape) * raw_init, requires_grad=True)
        else:
            self.LMWRaw = None

        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()

    @staticmethod
    def _inverseSoftplus(x):
        # used only for positive initialization of LMW = softplus(LMWRaw)
        if x <= 0:
            raise ValueError(_t('terminal_winit_must_be_positive_when_usew_true_e915f49f'))
        return math.log(math.expm1(float(x)))

    def _getW(self):
        # Return positive landmark weight: M x D or M x 1
        if not self.useW:
            return None
        return F.softplus(self.LMWRaw) + self.eps

    def _checkInput(self, x, mask=None):
        # x: B x L x D shape tensor
        if x.dim() != 3:
            raise ValueError(_t('terminal_x_must_be_b_x_l_x_d_but_got_shape_p0_0c23425b', p0=f'{tuple(x.shape)}'))
        if x.size(-1) != self.dimMid:
            raise ValueError(_t('terminal_x_size_1_must_be_dimmid_p0_but_got_p1_4b31f29a', p0=f'{self.dimMid}', p1=f'{x.size(-1)}'))

        if mask is None:
            return None

        # mask: B x L, True/1 means valid token; False/0 means padding token
        if mask.dim() != 2:
            raise ValueError(_t('terminal_mask_must_be_b_x_l_but_got_shape_p0_44ff5d0c', p0=f'{tuple(mask.shape)}'))
        if mask.size(0) != x.size(0) or mask.size(1) != x.size(1):
            raise ValueError(_t('terminal_mask_shape_p0_does_not_match_x_b_x_l_p1_99744a40', p0=f'{tuple(mask.shape)}', p1=f'{tuple(x.shape[:2])}'))
        return mask.to(device=x.device, dtype=torch.bool)

    def _weightedResidual(self, x):
        # x: B x L x D
        # LMs: M x D
        # return z: B x L x M x D
        W = self._getW()
        diff = x.unsqueeze(2) - self.LMs.unsqueeze(0).unsqueeze(0)  # B x L x M x D
        if W is not None:
            diff = diff * W.unsqueeze(0).unsqueeze(0)               # B x L x M x D

        zCap = self.kernelPara.get("z_cap", None)
        if zCap is not None:
            diff = diff.clamp(min=-float(zCap), max=float(zCap))
        return diff

    def _shiftedCosine(self, x):
        # weighted cosine similarity, shifted from [-1, 1] to [0, 1]
        # output: B x L x M
        W = self._getW()
        if self.scoreImpl == "matmul":
            # Algebraically identical to the broadcast form below, but avoids
            # materializing the B x L x M x D intermediate.
            B, L, D = x.shape
            x2 = x.reshape(B * L, D)
            if W is None:
                Wfull = None
                lm2 = self.LMs.T                              # D x M
                xNorm2 = x2.square().sum(-1, keepdim=True).expand(B * L, self.LMNum)
            else:
                Wfull = W if W.size(1) == D else W.expand(-1, D)
                lm2 = (self.LMs * Wfull.square()).T           # D x M, W^2 weighting
                xNorm2 = torch.einsum('bld,md->blm', x.square(), Wfull.square())
            dot = x2 @ lm2                                   # B*L x M
            dot = dot.reshape(B, L, self.LMNum)
            xNorm = xNorm2.clamp_min(self.eps).sqrt().reshape(B, L, self.LMNum)
            lmNorm2 = (lm2.square().sum(0) if W is None
                       else (self.LMs * Wfull).square().sum(-1))
            lmNorm = lmNorm2.clamp_min(self.eps).sqrt().unsqueeze(0).unsqueeze(0)
            cos = dot / (xNorm * lmNorm + self.eps)
            cos = cos.clamp(min=-1.0, max=1.0)
            return 0.5 * (cos + 1.0)

        x1 = x.unsqueeze(2)                                      # B x L x 1 x D
        lm1 = self.LMs.unsqueeze(0).unsqueeze(0)                 # 1 x 1 x M x D

        if W is not None:
            W1 = W.unsqueeze(0).unsqueeze(0)                     # 1 x 1 x M x D or 1 x 1 x M x 1
            x1 = x1 * W1
            lm1 = lm1 * W1

        dot = (x1 * lm1).sum(-1)                                 # B x L x M
        xNorm = x1.square().sum(-1).clamp_min(self.eps).sqrt()
        lmNorm = lm1.square().sum(-1).clamp_min(self.eps).sqrt()
        cos = dot / (xNorm * lmNorm + self.eps)
        cos = cos.clamp(min=-1.0, max=1.0)
        return 0.5 * (cos + 1.0)

    def computeDist(self, x):
        # x: B x L x D shape tensor
        # return dist: B x L x M
        # Note: `dist` here means landmark response score. Higher is closer/better for most kernels.

        kernel = self.kernel

        if kernel in {"rbf", "rbf_like", "rbf-like"}:
            # RBF-like similarity:
            # z      = W * (x - LM)
            # energy = mean(z^2)
            # dist   = exp(-energy), range roughly (0, 1]
            z = self._weightedResidual(x)                         # B x L x M x D
            dist = (-z.square().mean(-1)).exp()                    # B x L x M
            return dist

        if kernel in {"l2", "euclidean"}:
            # Euclidean distance converted to similarity:
            # raw d is smaller-is-better, so use 1 / (1 + d)
            z = self._weightedResidual(x)                         # B x L x M x D
            d = z.square().mean(-1).add(self.eps).sqrt()           # B x L x M
            dist = 1.0 / (1.0 + d)
            return dist

        if kernel in {"cos", "cosine"}:
            # cosine similarity shifted to [0, 1]
            return self._shiftedCosine(x)                          # B x L x M

        if kernel in {"dot", "scaled_dot", "dot_product", "scaled-dot"}:
            # Dot-product is logit-like and not bounded to [0, 1].
            # It is usually paired with actFunc='softmax' or 'topk_softmax'.
            scale = self.kernelPara.get("dot_scale", math.sqrt(float(self.dimMid)))
            if self.scoreImpl == "matmul":
                B, L, D = x.shape
                x2 = x.reshape(B * L, D)
                W = self._getW()
                if W is None:
                    lm2 = self.LMs.T
                else:
                    Wfull = W if W.size(1) == D else W.expand(-1, D)
                    lm2 = (self.LMs * Wfull.square()).T
                dist = (x2 @ lm2).reshape(B, L, self.LMNum) / max(float(scale), self.eps)
                return dist
            W = self._getW()
            x1 = x.unsqueeze(2)                                    # B x L x 1 x D
            lm1 = self.LMs.unsqueeze(0).unsqueeze(0)               # 1 x 1 x M x D
            if W is not None:
                W1 = W.unsqueeze(0).unsqueeze(0)
                x1 = x1 * W1
                lm1 = lm1 * W1
            dist = (x1 * lm1).sum(-1) / max(float(scale), self.eps) # B x L x M
            return dist

        if kernel in {"poly", "polynomial"}:
            # simple polynomial kernel based on shifted cosine
            base = self._shiftedCosine(x)                          # B x L x M
            degree = self.kernelPara.get("degree", 2)
            gamma = self.kernelPara.get("gamma", 1.0)
            coef0 = self.kernelPara.get("coef0", 0.0)
            return (float(gamma) * base + float(coef0)).pow(degree)

        if kernel == "custom":
            # customKernel should return B x L x M directly.
            # It should follow the same convention if possible: higher is better.
            if self.customKernel is None:
                raise ValueError(_t('terminal_kernel_custom_requires_customkernel_cb0714d9'))
            W = self._getW()
            dist = self.customKernel(x, self.LMs, W, **self.kernelPara)
            if dist.shape != (x.size(0), x.size(1), self.LMNum):
                raise ValueError(_t('terminal_customkernel_must_return_b_x_l_x_m_got_shape_p0_c103aa3c', p0=f'{tuple(dist.shape)}'))
            return dist

        raise ValueError(_t('terminal_unsupported_kernel_p0_d04a583f', p0=f'{self.kernel}'))

    def _actDim(self):
        # dist shape is B x L x M
        # actDim='L'  : each landmark selects tokens
        # actDim='LM' : each token selects landmarks
        if isinstance(self.actDim, int):
            return self.actDim
        key = str(self.actDim).lower().strip()
        if key in {"l", "token", "tokens", "seq", "sequence", "length"}:
            return 1
        if key in {"lm", "landmark", "landmarks", "m"}:
            return -1
        raise ValueError(_t('terminal_actdim_should_be_l_token_or_lm_landmark_a7ff71f7'))

    def _applyMaskForAct(self, dist, mask, dim):
        # Before softmax/topk over L, padding tokens should be removed by -inf.
        # For activation over LM, mask is handled after activation and before pooling/reassign.
        if mask is None:
            return dist
        if dim == 1:
            return dist.masked_fill(~mask.unsqueeze(-1), -torch.finfo(dist.dtype).max)
        return dist

    def _applyActFunc(self, dist, mask=None):
        # dist: B x L x M
        # return response: B x L x M
        actFunc = self.actFunc

        # If user passes a callable / nn.Module, use it directly.
        # Masked padding positions are still zeroed afterwards.
        if callable(actFunc) and not isinstance(actFunc, str):
            response = actFunc(dist)
            if mask is not None:
                response = response * mask.unsqueeze(-1).to(response.dtype)
            return response

        act = str(actFunc).lower().strip()
        dim = self._actDim()
        dist2 = self._applyMaskForAct(dist, mask, dim)

        if act in {"none", "identity", "raw"}:
            response = dist

        elif act == "sigmoid":
            response = torch.sigmoid(dist)

        elif act == "softmax":
            response = F.softmax(dist2, dim=dim)

        elif act in {"topk", "topk_softmax", "top-k", "top-k-softmax"}:
            if self.topK is None:
                raise ValueError(_t('terminal_topk_must_be_provided_when_actfunc_is_topk_topk_softmax_db4e3989'))
            k = min(int(self.topK), dist.size(dim))
            val, idx = torch.topk(dist2, k=k, dim=dim)

            if act in {"topk", "top-k"}:
                # keep original top-k score, zero elsewhere
                response = torch.zeros_like(dist)
                response.scatter_(dim, idx, val)
            else:
                # keep top-k positions, then softmax inside top-k only
                weight = F.softmax(val, dim=dim)
                response = torch.zeros_like(dist)
                response.scatter_(dim, idx, weight)

        else:
            raise ValueError(_t('terminal_unsupported_actfunc_p0_96592a3b', p0=f'{self.actFunc}'))

        # Padding positions should not contribute to later pooling/reassignment.
        if mask is not None:
            response = response * mask.unsqueeze(-1).to(response.dtype)
        return response

    def _poolResponse(self, response, mask=None):
        # response: B x L x M
        # return pooled: B x M
        if self.pool == "mean":
            if mask is None:
                return response.mean(1)
            denom = mask.sum(1).clamp_min(1).to(response.dtype).unsqueeze(-1)  # B x 1
            return response.sum(1) / denom

        if self.pool == "sum":
            return response.sum(1)

        if self.pool == "max":
            if mask is None:
                return response.max(1).values
            response2 = response.masked_fill(~mask.unsqueeze(-1), -torch.finfo(response.dtype).max)
            pooled = response2.max(1).values
            # If one sample has no valid token, avoid returning -inf.
            empty = mask.sum(1) == 0
            if empty.any():
                pooled[empty] = 0.0
            return pooled

        raise ValueError(_t('terminal_pool_should_be_mean_sum_or_max_e99902b1'))

    def _reassignResponse(self, response):
        # response: B x L x M
        # transferPara: M x dimOut
        # return reassign: B x L x dimOut
        # This is the token-wise landmark reassignment / reconstruction-like path.
        return torch.einsum('blm,mo->blo', response, self.transferPara)

    def forward(
        self,
        x,
        mask=None,
        returnPool=False,
        returnReassign=False,
        returnDetails=False,
        detachDetails=True,
    ):
        # x: B x L x D shape tensor
        # mask: optional B x L tensor, True/1 means valid token
        # default return out: B x dimOut
        # optional extra:
        #   pooled   : B x M
        #   reassign : B x L x dimOut
        #   details  : dist/response, usually detached for debugging

        mask = self._checkInput(x, mask)

        # 1) compute landmark response score: B x L x M
        dist = self.computeDist(x)

        # 2) optional activation / selection: identity, softmax, topk_softmax, ...
        response = self._applyActFunc(dist, mask=mask)
        response = self.dropout(response)

        # 3) summarize token dimension L: B x L x M -> B x M
        #    This pooled path is used for the default B x dimOut output.
        pooled = self._poolResponse(response, mask=mask)

        # 4) map pooled landmark response to output: B x M -> B x dimOut
        out = torch.einsum('bm,mo->bo', pooled, self.transferPara)

        # Apply the unmodified off-diagonal similarity penalty.
        if not (returnPool or returnReassign or returnDetails):
            return out

        extra = {}

        if returnPool:
            # pooled may be useful for downstream classifiers or analysis.
            # Keep its gradient because it may be used as a model output.
            extra["pooled"] = pooled

        if returnReassign:
            # token-wise reassignment: B x L x M times M x dimOut -> B x L x dimOut
            # Keep its gradient because it may be used by later network layers.
            extra["reassign"] = self._reassignResponse(response)

        if returnDetails:
            # details are mainly for debugging/visualization.
            # detachDetails=True avoids accidentally keeping the full autograd graph.
            if detachDetails:
                extra["dist"] = dist.detach()
                extra["response"] = response.detach()
            else:
                extra["dist"] = dist
                extra["response"] = response

        return out, extra

    def landmarkSimilarity(self, absolute=False):
        # return M x M cosine similarity among landmarks
        LM = F.normalize(self.LMs, dim=-1)
        sim = LM @ LM.t()
        if absolute:
            sim = sim.abs()
        return sim

    def landmarkDiversityLoss(self, margin=0.0, absolute=False):
        # Penalize similar landmarks to reduce landmark collapse.
        # This is landmark-landmark cosine penalty, not token-token penalty,
        # because landmarks are the learnable prototypes that may collapse.
        if self.LMNum <= 1:
            return torch.zeros((), device=self.LMs.device, dtype=self.LMs.dtype)

        sim = self.landmarkSimilarity(absolute=absolute)
        eye = torch.eye(self.LMNum, device=sim.device, dtype=torch.bool)
        simOff = sim[~eye]

        # Only similarity larger than margin is penalized.
        # With absolute=False, opposite directions are not penalized.
        loss = F.relu(simOff - float(margin)).square().mean()
        return loss


class LandMarkLayer4D(nn.Module):
    """Minimal BCHW wrapper around LandMarkLayer3D.

    The wrapper treats every spatial position as one token:
        B x C x H x W -> B x (H*W) x C
    Then it calls the 3D core. It does not perform convolution, patch unfold,
    or multiscale processing. Those are handled by HierarchicalCNNLandMarkClassifier.

    Parameters mostly match LandMarkLayer3D. Here dimMid must equal the input
    channel count C. The default kernel is 'cosine', which is often convenient
    for image feature maps.
    """

    def __init__(
        self,
        dimMid,
        LMNum,
        dimOut,
        kernel="cosine",
        actFunc="identity",
        actDim="LM",
        pool="mean",
        topK=None,
        useW=True,
        wPerFeature=True,
        wInit=1.0,
        kernelPara=None,
        customKernel: Optional[Callable] = None,
        dropout=0.0,
        eps=1e-8,
    ):
        super().__init__()

        # For BCHW input, dimMid should match C.
        # This wrapper does not use unfold/conv/projection yet.
        # It only treats each spatial position as one token:
        #     x:      B x C x H x W
        #     tokens: B x (H*W) x C
        self.dimMid = int(dimMid)
        self.LMNum = int(LMNum)
        self.dimOut = int(dimOut)

        self.layer3D = LandMarkLayer3D(
            dimMid=dimMid,
            LMNum=LMNum,
            dimOut=dimOut,
            kernel=kernel,
            actFunc=actFunc,
            actDim=actDim,
            pool=pool,
            topK=topK,
            useW=useW,
            wPerFeature=wPerFeature,
            wInit=wInit,
            kernelPara=kernelPara,
            customKernel=customKernel,
            dropout=dropout,
            eps=eps,
        )

    @property
    def LMs(self):
        # Keep first-draft style access: model.LMs
        return self.layer3D.LMs

    @property
    def transferPara(self):
        # Keep first-draft style access: model.transferPara
        return self.layer3D.transferPara

    def _checkInput4D(self, x, mask=None):
        # x: B x C x H x W shape tensor
        if x.dim() != 4:
            raise ValueError(_t('terminal_x_must_be_b_x_c_x_h_x_w_but_got_shape_p0_8582dd22', p0=f'{tuple(x.shape)}'))
        if x.size(1) != self.dimMid:
            raise ValueError(_t('terminal_x_size_1_must_be_dimmid_p0_but_got_p1_fde77866', p0=f'{self.dimMid}', p1=f'{x.size(1)}'))

        if mask is None:
            return None

        # mask can be B x H x W or B x 1 x H x W.
        # True/1 means valid spatial position.
        if mask.dim() == 4 and mask.size(1) == 1:
            mask = mask[:, 0]
        if mask.dim() != 3:
            raise ValueError(_t('terminal_mask_must_be_b_x_h_x_w_or_b_x_1_x_h_x_w_got_shape_p0_21084109', p0=f'{tuple(mask.shape)}'))
        if mask.size(0) != x.size(0) or mask.size(1) != x.size(2) or mask.size(2) != x.size(3):
            raise ValueError(
                _t('terminal_mask_shape_p0_does_not_match_x_b_x_h_x_w_p1_41d88164', p0=f'{tuple(mask.shape)}', p1=f'{(x.size(0), x.size(2), x.size(3))}')
            )
        return mask.to(device=x.device, dtype=torch.bool)

    def _toTokens(self, x):
        # x: B x C x H x W
        # return tokens: B x (H*W) x C
        return x.flatten(2).transpose(1, 2).contiguous()

    def _maskToTokens(self, mask):
        # mask: B x H x W
        # return maskToken: B x (H*W)
        if mask is None:
            return None
        return mask.flatten(1).contiguous()

    def _tokenToMap(self, z, H, W):
        # z: B x (H*W) x D2
        # return B x D2 x H x W
        return z.transpose(1, 2).contiguous().view(z.size(0), z.size(2), H, W)

    def computeDist(self, x):
        # x: B x C x H x W
        # return distMap: B x M x H x W
        self._checkInput4D(x, mask=None)
        B, C, H, W = x.shape
        tokens = self._toTokens(x)                         # B x (H*W) x C
        dist = self.layer3D.computeDist(tokens)             # B x (H*W) x M
        return self._tokenToMap(dist, H, W)                 # B x M x H x W

    def forward(
        self,
        x,
        mask=None,
        returnPool=False,
        returnReassign=False,
        returnDetails=False,
        detachDetails=True,
    ):
        # x: B x C x H x W shape tensor
        # mask: optional B x H x W or B x 1 x H x W tensor
        # default return out: B x dimOut
        # optional extra:
        #   pooled      : B x M
        #   reassign    : B x dimOut x H x W
        #   distMap     : B x M x H x W, usually detached for debugging
        #   responseMap : B x M x H x W, usually detached for debugging

        mask = self._checkInput4D(x, mask)
        B, C, H, W = x.shape

        tokens = self._toTokens(x)                          # B x (H*W) x C
        maskToken = self._maskToTokens(mask)                # B x (H*W) or None

        result = self.layer3D(
            tokens,
            mask=maskToken,
            returnPool=returnPool,
            returnReassign=returnReassign,
            returnDetails=returnDetails,
            detachDetails=detachDetails,
        )

        if not (returnPool or returnReassign or returnDetails):
            return result

        out, extra3D = result
        extra = {}

        if "pooled" in extra3D:
            extra["pooled"] = extra3D["pooled"]

        if "reassign" in extra3D:
            # 3D core returns B x (H*W) x dimOut.
            # 4D wrapper returns B x dimOut x H x W, which is more natural for images.
            extra["reassign"] = self._tokenToMap(extra3D["reassign"], H, W)

        if "dist" in extra3D:
            # 3D core details use token layout B x (H*W) x M.
            # 4D wrapper exposes map layout B x M x H x W.
            extra["distMap"] = self._tokenToMap(extra3D["dist"], H, W)

        if "response" in extra3D:
            extra["responseMap"] = self._tokenToMap(extra3D["response"], H, W)

        return out, extra

    def landmarkSimilarity(self, absolute=False):
        return self.layer3D.landmarkSimilarity(absolute=absolute)

    def landmarkDiversityLoss(self, margin=0.0, absolute=False):
        return self.layer3D.landmarkDiversityLoss(margin=margin, absolute=absolute)


# Public alias for the 3D token-level core.
LandMarkTokenLayer = LandMarkLayer3D



def _reduceEvidence(evidence, mask=None, reduce="mean"):
    """Reduce evidence over its middle dimension.

    Parameters
    ----------
    evidence : Tensor
        B x L2 x numCls. L2 may be token/patch positions, or scale/layer index.
    mask : Tensor or None
        Optional B x L2 boolean mask. True means valid position.
    reduce : {'mean', 'sum', 'max'}
        Aggregation rule.
    """
    reduce = str(reduce).lower().strip()

    if mask is not None:
        mask = mask.to(device=evidence.device, dtype=torch.bool)
        evidenceMasked = evidence * mask.unsqueeze(-1).to(evidence.dtype)
    else:
        evidenceMasked = evidence

    if reduce == "mean":
        if mask is None:
            return evidence.mean(1)
        denom = mask.sum(1).clamp_min(1).to(evidence.dtype).unsqueeze(-1)
        return evidenceMasked.sum(1) / denom

    if reduce == "sum":
        return evidenceMasked.sum(1)

    if reduce == "max":
        if mask is None:
            return evidence.max(1).values
        evidence2 = evidence.masked_fill(~mask.unsqueeze(-1), -torch.finfo(evidence.dtype).max)
        out = evidence2.max(1).values
        empty = mask.sum(1) == 0
        if empty.any():
            out[empty] = 0.0
        return out

    raise ValueError(_t('terminal_reduce_should_be_mean_sum_or_max_3f36593a'))


def _runLandMarkScales(
    LMHead,
    feaList,
    maskList=None,
    readout="reassign",
    evidenceReduce="mean",
    scaleBalanced=True,
):
    """Run one or multiple LandMark heads on hierarchical feature scales.

    Parameters
    ----------
    LMHead : LandMarkLayer3D or list/ModuleList[LandMarkLayer3D]
        If a single module is given, all scales share the same landmarks and
        transferPara. If a list is given, each scale/layer has its own head.
    feaList : list[Tensor]
        One tensor per scale/layer, each with shape B x L_i x D. L_i may differ
        across scales because CNN/attention downsampling changes token count.
    maskList : list[Tensor] or None
        Optional B x L_i boolean masks. True means valid token/patch.
    readout : {'reassign', 'pool'}
        'reassign': each scale returns local evidence B x L_i x numCls.
        'pool': each scale returns one pooled evidence vector B x numCls.
    evidenceReduce : {'mean', 'sum', 'max'}
        Rule used to reduce evidence to logits.
    scaleBalanced : bool
        Only changes readout='reassign'.
        True:  first reduce evidence inside each scale -> B x numCls, then
               reduce across scales -> B x numCls. This prevents high-resolution
               scales from dominating only because they contain more tokens.
        False: concatenate all local evidence positions and reduce once. This
               treats every token/patch as one vote.

    Returns
    -------
    logits : Tensor
        B x numCls.
    evidence : Tensor
        If readout='reassign': B x sum(L_i) x numCls.
        If readout='pool': B x nScale x numCls.
    evidenceMask : Tensor or None
        Mask aligned with evidence for readout='reassign'.
    scaleEvidence : Tensor
        B x nScale x numCls. For readout='pool', this is the same as evidence.
        For readout='reassign', this is per-scale reduced local evidence.
    """
    readout = str(readout).lower().strip()
    if maskList is None:
        maskList = [None for _ in feaList]
    if len(feaList) != len(maskList):
        raise ValueError(_t('terminal_fealist_and_masklist_should_have_the_same_length_69d75eae'))

    if isinstance(LMHead, (nn.ModuleList, list, tuple)):
        headList = list(LMHead)
        if len(headList) != len(feaList):
            raise ValueError(_t('terminal_when_lmhead_is_a_list_modulelist_it_should_have_one_head_per_scale_21a9d654'))
    else:
        # shared LandMark head: all scales use the same LMs/transferPara
        headList = [LMHead for _ in feaList]

    if readout in {"pool", "pooled", "scale"}:
        evList = []
        for head, fea, mask in zip(headList, feaList, maskList):
            # out is B x numCls because LandMarkLayer3D uses pooled response internally.
            out = head(fea, mask=mask)
            evList.append(out.unsqueeze(1))
        evidence = torch.cat(evList, dim=1)                    # B x nScale x numCls
        scaleEvidence = evidence
        logits = _reduceEvidence(scaleEvidence, mask=None, reduce=evidenceReduce)
        evidenceMask = None
        return logits, evidence, evidenceMask, scaleEvidence

    if readout in {"reassign", "local", "token", "patch"}:
        evList = []
        maskOutList = []
        scaleEvList = []
        for head, fea, mask in zip(headList, feaList, maskList):
            # reassign is B x L_i x numCls.
            _, extra = head(fea, mask=mask, returnReassign=True)
            ev = extra["reassign"]
            evList.append(ev)

            if mask is None:
                maskOut = torch.ones(fea.size(0), fea.size(1), device=fea.device, dtype=torch.bool)
            else:
                maskOut = mask.to(device=fea.device, dtype=torch.bool)
            maskOutList.append(maskOut)

            # scaleEvidence is always B x 1 x numCls for this scale.
            # It is used for scale-balanced classification and is also useful to inspect
            # how much each scale contributes after local evidence has been summarized.
            scaleEv = _reduceEvidence(ev, mask=maskOut, reduce=evidenceReduce)
            scaleEvList.append(scaleEv.unsqueeze(1))

        evidence = torch.cat(evList, dim=1)                    # B x (sum_i L_i) x numCls
        evidenceMask = torch.cat(maskOutList, dim=1)           # B x (sum_i L_i)
        scaleEvidence = torch.cat(scaleEvList, dim=1)          # B x nScale x numCls

        if scaleBalanced:
            # Each scale contributes one reduced evidence vector, regardless of L_i.
            logits = _reduceEvidence(scaleEvidence, mask=None, reduce=evidenceReduce)
        else:
            # Every token/patch contributes one vote; high-resolution scales have more votes.
            logits = _reduceEvidence(evidence, mask=evidenceMask, reduce=evidenceReduce)
        return logits, evidence, evidenceMask, scaleEvidence

    raise ValueError(_t('terminal_readout_should_be_reassign_or_pool_cc756b3d'))




def _asList(x, n, name):
    # Utility: convert None/single/list input to a list with length n.
    if x is None:
        return [None for _ in range(n)]
    if isinstance(x, (list, tuple, nn.ModuleList)):
        if len(x) != n:
            raise ValueError(_t('terminal_p0_should_have_length_p1_got_p2_0f9ffb19', p0=f'{name}', p1=f'{n}', p2=f'{len(x)}'))
        return list(x)
    return [x for _ in range(n)]


def _to2tuple(x, name):
    # Utility for image patch parameters. Accept int or length-2 tuple/list.
    if isinstance(x, (list, tuple)):
        if len(x) != 2:
            raise ValueError(_t('terminal_p0_should_be_an_int_or_a_length_2_tuple_list_368d999d', p0=f'{name}'))
        return int(x[0]), int(x[1])
    return int(x), int(x)


def _resizeMask1D(mask, targetL):
    # Resize B x L boolean mask to B x targetL using nearest interpolation.
    # This is a size-matching helper for hierarchical downsampling.
    # For strict semantics, users can provide custom mask/downsample logic upstream.
    if mask is None:
        return None
    if mask.size(1) == targetL:
        return mask.to(dtype=torch.bool)
    m = mask.to(dtype=torch.float32).unsqueeze(1)                # B x 1 x L
    m = F.interpolate(m, size=int(targetL), mode="nearest")      # B x 1 x targetL
    return (m[:, 0] > 0.5)


def _resizeMask2D(mask, targetHW):
    # Resize B x H x W boolean mask to B x H2 x W2 using nearest interpolation.
    if mask is None:
        return None
    H2, W2 = int(targetHW[0]), int(targetHW[1])
    if mask.size(1) == H2 and mask.size(2) == W2:
        return mask.to(dtype=torch.bool)
    m = mask.to(dtype=torch.float32).unsqueeze(1)                # B x 1 x H x W
    m = F.interpolate(m, size=(H2, W2), mode="nearest")          # B x 1 x H2 x W2
    return (m[:, 0] > 0.5)


def _defaultConvStage1D(dimIn, dimOut, kernelSize, stride=1, norm="none"):
    # One hierarchical CNN stage for B x C x L features.
    # stride>1 gives sequence downsampling.
    pad = int(kernelSize) // 2
    layers = [nn.Conv1d(dimIn, dimOut, kernel_size=int(kernelSize), stride=int(stride), padding=pad)]
    if str(norm).lower() == "batch":
        layers.append(nn.BatchNorm1d(dimOut))
    layers.append(nn.GELU())
    return nn.Sequential(*layers)


def _defaultConvStage2D(dimIn, dimOut, kernelSize, stride=1, norm="none"):
    # One hierarchical CNN stage for B x C x H x W features.
    # stride>1 gives spatial downsampling.
    pad = int(kernelSize) // 2
    layers = [nn.Conv2d(dimIn, dimOut, kernel_size=int(kernelSize), stride=int(stride), padding=pad)]
    if str(norm).lower() == "batch":
        layers.append(nn.BatchNorm2d(dimOut))
    layers.append(nn.GELU())
    return nn.Sequential(*layers)


def _callResizeFunc(func, x, size):
    # Call a custom up/down sampling function in a tolerant way.
    # Preferred signature: func(x, size)
    # Also accepts plain nn.Module style: func(x)
    if func is None:
        return x
    try:
        return func(x, size)
    except TypeError:
        return func(x)


class HierarchicalCNNLandMarkClassifier(nn.Module):
    """Hierarchical CNN multiscale backbone + LandMark classifier.

    This module builds true hierarchical multiscale representations, not
    parallel multi-kernel branches. Each CNN stage consumes the previous stage
    output. Stride or custom downSampleFuncs can reduce L/H/W, so different
    scales may have different token counts. Each stage channel dimension is
    projected to lmDim before it is passed to LandMarkLayer3D.

    Important parameters
    --------------------
    dimIn : int
        Input feature/channel dimension. For BF it is raw feature length F;
        for BLD it is D; for BCHW it is C.
    numCls : int
        Number of output classes. LandMark transferPara maps M landmarks to numCls.
    channelList : sequence[int]
        Output channel count of each CNN stage. Length defines nScale.
    filterSizeList : sequence[int]
        Kernel size of each CNN stage. Must have the same length as channelList.
    strideList : sequence[int] or None
        Stage stride. Default is (1, 2, 2, ...), giving hierarchical downsampling.
    lmDim : int
        Unified feature dimension consumed by LandMark heads. Projectors map
        channelList[i] -> lmDim for every scale.
    liftType, liftDim, customLift :
        Used only when inputFormat='BF'. They lift raw B x F features to
        B x F x liftDim before the CNN1D path. Default liftType='monotonic'.
    posEncType, posMaxLen, customPosEnc :
        Optional positional encoding applied after each stage projector. CNN
        defaults to posEncType='none'. If enabled, posMaxLen must cover the
        largest token count, e.g. H*W for BCHW.
    stageList : list[nn.Module] or None
        Optional custom stages. Each stage should output the corresponding
        channelList[i] channels.
    downSampleFuncs : list[nn.Module/callable] or None
        Optional functions applied before each stage. Use this when downsampling
        should be separated from convolution. If used, strideList is often all 1.
    upSampleFuncs : list[nn.Module/callable] or None
        Optional functions used only when returning BCHW evidence maps. They map
        scale evidence maps back to the original H/W for visualization.
    shareLMHead : bool
        True means all scales share the same landmarks. False gives each scale
        its own LandMarkLayer3D.
    readout : {'reassign', 'pool'}
        'reassign' keeps local token/patch class evidence. 'pool' only keeps one
        class evidence vector per scale.
    scaleBalanced : bool
        Only affects readout='reassign'. True means classification first reduces
        local evidence within each scale and then across scales; False means all
        token/patch positions from all scales are reduced together.
    """

    def __init__(
        self,
        dimIn,
        numCls,
        channelList=(64, 128, 256),
        filterSizeList=(3, 3, 3),
        lmDim=128,
        LMNum=32,
        inputFormat="BLD",
        strideList=None,
        stageList=None,
        downSampleFuncs=None,
        upSampleFuncs=None,
        shareLMHead=True,
        kernel=None,
        actFunc="softmax",
        actDim="LM",
        readout="reassign",
        evidenceReduce="mean",
        scaleBalanced=True,
        pool="mean",
        dropout=0.0,
        useW=True,
        wPerFeature=True,
        topK=None,
        norm="none",
        liftType="monotonic",
        liftDim=None,
        customLift: Optional[Callable] = None,
        posEncType="none",
        posMaxLen=None,
        customPosEnc: Optional[Callable] = None,
    ):
        super().__init__()

        # Hierarchical CNN-based data processing.
        #
        # BLD path:
        #     x: B x L x D
        #     internal CNN feature: B x C_i x L_i
        #     projector: C_i -> lmDim
        #     token feature for LMHead: B x L_i x lmDim
        #
        # BCHW path:
        #     x: B x C x H x W
        #     internal CNN feature: B x C_i x H_i x W_i
        #     projector: C_i -> lmDim
        #     token feature for LMHead: B x (H_i*W_i) x lmDim
        #
        # channelList and filterSizeList define true hierarchical stages.
        # Stages process features sequentially.
        # scaleBalanced only controls how reassign evidence is reduced to logits;
        # it does not change the local evidence or evidence maps returned for analysis.
        self.dimIn = int(dimIn)
        self.numCls = int(numCls)
        self.channelList = [int(c) for c in channelList]
        self.filterSizeList = [int(k) for k in filterSizeList]
        self.lmDim = int(lmDim)
        self.LMNum = int(LMNum)
        self.inputFormat = str(inputFormat).upper().strip()
        self.shareLMHead = bool(shareLMHead)
        self.readout = str(readout).lower().strip()
        self.evidenceReduce = str(evidenceReduce).lower().strip()
        self.scaleBalanced = bool(scaleBalanced)
        self.pool = str(pool).lower().strip()
        self.upSampleFuncs = upSampleFuncs

        if self.inputFormat not in {"BF", "BLD", "BCHW"}:
            raise ValueError(_t('terminal_inputformat_should_be_bf_bld_or_bchw_9a9cec21'))
        if len(self.channelList) != len(self.filterSizeList):
            raise ValueError(_t('terminal_channellist_and_filtersizelist_should_have_the_same_length_39538662'))
        self.nScale = len(self.channelList)
        if self.nScale <= 0:
            raise ValueError(_t('terminal_channellist_filtersizelist_should_not_be_empty_14d15103'))

        if strideList is None:
            # Default: first stage keeps length/size, later stages downsample by 2.
            self.strideList = [1] + [2 for _ in range(self.nScale - 1)]
        else:
            self.strideList = [int(s) for s in strideList]
            if len(self.strideList) != self.nScale:
                raise ValueError(_t('terminal_stridelist_should_have_the_same_length_as_channellist_b498bdbc'))

        # BF -> BFD feature lifting. For inputFormat='BF', dimIn means raw feature length F.
        # After lifting, the tensor becomes B x F x liftDim and then follows the BLD/CNN1D path.
        if self.inputFormat == "BF":
            self.feaLen = self.dimIn
            self.liftDim = int(self.lmDim if liftDim is None else liftDim)
            self.featureLift = FeatureLift(self.feaLen, self.liftDim, liftType=liftType, customLift=customLift)
            self._cnnInputDim = self.liftDim
        else:
            self.feaLen = None
            self.liftDim = None if liftDim is None else int(liftDim)
            self.featureLift = None
            self._cnnInputDim = self.dimIn

        # Optional positional encoding for CNN features. Default is none.
        # It is added after each stage projector, when features are B x L_i x lmDim.
        self.posEncType = "none" if posEncType is None else str(posEncType).lower().strip()
        if self.posEncType in {"none", "identity", "no"}:
            self.posMaxLen = None if posMaxLen is None else int(posMaxLen)
        else:
            if posMaxLen is None:
                # BF has a known feature length. BLD/BCHW do not, so use a practical default.
                posMaxLen = self.feaLen if self.inputFormat == "BF" else 4096
            self.posMaxLen = int(posMaxLen)
        self.posEnc = PositionalEncoding(
            self.lmDim,
            posEncType=self.posEncType,
            maxLen=self.posMaxLen,
            customPosEnc=customPosEnc,
        )

        # Optional custom downsampling functions.
        # Each function is applied before the corresponding stage.
        # Typical use: downSampleFuncs=[None, nn.MaxPool1d(2), nn.MaxPool1d(2)]
        # If downSampleFuncs is used, users often set strideList=(1,1,1).
        self.downSampleFuncs = nn.ModuleList()
        for f in _asList(downSampleFuncs, self.nScale, "downSampleFuncs"):
            if f is None:
                self.downSampleFuncs.append(nn.Identity())
            elif isinstance(f, nn.Module):
                self.downSampleFuncs.append(f)
            else:
                # wrap callable object so ModuleList can hold it
                self.downSampleFuncs.append(_CallableModule(f))

        # Build CNN stages.
        # stageList can be custom modules; if provided, each stage should preserve the expected layout:
        # BLD internal:  B x C_in x L -> B x channelList[i] x L_i
        # BCHW internal: B x C_in x H x W -> B x channelList[i] x H_i x W_i
        if stageList is not None:
            stageList = _asList(stageList, self.nScale, "stageList")
            self.stageBlocks = nn.ModuleList(stageList)
        else:
            self.stageBlocks = nn.ModuleList()
            prevC = self._cnnInputDim
            for outC, k, s in zip(self.channelList, self.filterSizeList, self.strideList):
                if k % 2 == 0:
                    raise ValueError(_t('terminal_filtersizelist_should_use_odd_kernel_sizes_for_same_padding_stages_6752e4e4'))
                if self.inputFormat in {"BF", "BLD"}:
                    self.stageBlocks.append(_defaultConvStage1D(prevC, outC, k, stride=s, norm=norm))
                else:
                    self.stageBlocks.append(_defaultConvStage2D(prevC, outC, k, stride=s, norm=norm))
                prevC = outC

        # Project each stage channel dimension to lmDim so all stages can share LandMark heads.
        self.projectors = nn.ModuleList()
        for c in self.channelList:
            if self.inputFormat in {"BF", "BLD"}:
                self.projectors.append(nn.Conv1d(c, self.lmDim, kernel_size=1))
            else:
                self.projectors.append(nn.Conv2d(c, self.lmDim, kernel_size=1))

        if kernel is None:
            if self.inputFormat == "BCHW":
                kernel = "cosine"
            elif self.inputFormat == "BF":
                kernel = "rbf"
            else:
                kernel = "dot"

        def _makeLMHead():
            return LandMarkLayer3D(
                dimMid=self.lmDim,
                LMNum=self.LMNum,
                dimOut=self.numCls,
                kernel=kernel,
                actFunc=actFunc,
                actDim=actDim,
                pool=self.pool,
                topK=topK,
                useW=useW,
                wPerFeature=wPerFeature,
                dropout=dropout,
            )

        if self.shareLMHead:
            self.LMHead = _makeLMHead()
        else:
            self.LMHead = nn.ModuleList([_makeLMHead() for _ in range(self.nScale)])

    def _checkInput(self, x, mask=None):
        if self.inputFormat == "BF":
            if x.dim() != 2:
                raise ValueError(_t('terminal_bf_input_should_be_b_x_f_got_shape_p0_55613893', p0=f'{tuple(x.shape)}'))
            if x.size(1) != self.dimIn:
                raise ValueError(_t('terminal_x_size_1_should_be_feature_length_dimin_p0_got_p1_0ca0dd1b', p0=f'{self.dimIn}', p1=f'{x.size(1)}'))
            if mask is not None:
                if mask.dim() != 2 or mask.size(0) != x.size(0) or mask.size(1) != x.size(1):
                    raise ValueError(_t('terminal_bf_mask_should_be_b_x_f_f85a4c51'))
                mask = mask.to(device=x.device, dtype=torch.bool)
            return mask

        if self.inputFormat == "BLD":
            if x.dim() != 3:
                raise ValueError(_t('terminal_bld_input_should_be_b_x_l_x_d_got_shape_p0_c0199225', p0=f'{tuple(x.shape)}'))
            if x.size(-1) != self.dimIn:
                raise ValueError(_t('terminal_x_size_1_should_be_dimin_p0_got_p1_fb780352', p0=f'{self.dimIn}', p1=f'{x.size(-1)}'))
            if mask is not None:
                if mask.dim() != 2 or mask.size(0) != x.size(0) or mask.size(1) != x.size(1):
                    raise ValueError(_t('terminal_bld_mask_should_be_b_x_l_c224495b'))
                mask = mask.to(device=x.device, dtype=torch.bool)
            return mask

        if x.dim() != 4:
            raise ValueError(_t('terminal_bchw_input_should_be_b_x_c_x_h_x_w_got_shape_p0_1232ffb2', p0=f'{tuple(x.shape)}'))
        if x.size(1) != self.dimIn:
            raise ValueError(_t('terminal_x_size_1_should_be_dimin_p0_got_p1_37700a40', p0=f'{self.dimIn}', p1=f'{x.size(1)}'))
        if mask is not None:
            if mask.dim() == 4 and mask.size(1) == 1:
                mask = mask[:, 0]
            if mask.dim() != 3 or mask.size(0) != x.size(0) or mask.size(1) != x.size(2) or mask.size(2) != x.size(3):
                raise ValueError(_t('terminal_bchw_mask_should_be_b_x_h_x_w_or_b_x_1_x_h_x_w_f04991c3'))
            mask = mask.to(device=x.device, dtype=torch.bool)
        return mask

    def _makeScales(self, x, mask=None):
        # return:
        #   feaList: list of B x L_i x lmDim
        #   maskList: list of B x L_i masks
        #   shapeList: for BLD, [(L_i,)], for BCHW, [(H_i,W_i)]
        feaList, maskList, shapeList = [], [], []

        if self.inputFormat in {"BF", "BLD"}:
            # BF is first lifted to B x F x liftDim, then treated as BLD with L=F.
            xSeq = self.featureLift(x) if self.inputFormat == "BF" else x
            h = xSeq.transpose(1, 2).contiguous()                 # B x D_in x L
            curMask = mask
            for i, (down, stage, proj) in enumerate(zip(self.downSampleFuncs, self.stageBlocks, self.projectors)):
                h = down(h)
                h = stage(h)                                      # B x C_i x L_i
                hProj = proj(h)                                   # B x lmDim x L_i
                fea = hProj.transpose(1, 2).contiguous()           # B x L_i x lmDim
                curMask = _resizeMask1D(curMask, fea.size(1))
                fea = self.posEnc(fea, mask=curMask)
                feaList.append(fea)
                maskList.append(curMask)
                shapeList.append((fea.size(1),))
            return feaList, maskList, shapeList

        # BCHW path
        h = x                                                       # B x C x H x W
        curMask = mask
        for i, (down, stage, proj) in enumerate(zip(self.downSampleFuncs, self.stageBlocks, self.projectors)):
            h = down(h)
            h = stage(h)                                           # B x C_i x H_i x W_i
            hProj = proj(h)                                        # B x lmDim x H_i x W_i
            B, D, H, W = hProj.shape
            fea = hProj.flatten(2).transpose(1, 2).contiguous()     # B x (H_i*W_i) x lmDim
            curMask = _resizeMask2D(curMask, (H, W))
            maskToken = None if curMask is None else curMask.flatten(1).contiguous()
            fea = self.posEnc(fea, mask=maskToken)
            feaList.append(fea)
            maskList.append(maskToken)
            shapeList.append((H, W))
        return feaList, maskList, shapeList

    def _splitEvidence(self, evidence, shapeList):
        # Split B x sum(L_i) x numCls evidence into a list by scale.
        evList = []
        st = 0
        for shp in shapeList:
            if len(shp) == 1:
                L = int(shp[0])
            else:
                L = int(shp[0]) * int(shp[1])
            evList.append(evidence[:, st:st + L, :])
            st += L
        return evList

    def _evidenceToMapList(self, evidence, shapeList):
        # Convert concatenated evidence to multi-scale maps.
        # return list of B x numCls x H_i x W_i
        if self.inputFormat != "BCHW":
            raise ValueError(_t('terminal_evidence_maps_are_only_available_for_bchw_input_dabb37b4'))
        evList = self._splitEvidence(evidence, shapeList)
        mapList = []
        for ev, (H, W) in zip(evList, shapeList):
            B = ev.size(0)
            m = ev.view(B, int(H), int(W), self.numCls).permute(0, 3, 1, 2).contiguous()
            mapList.append(m)
        return mapList

    def _upsampleEvidenceMaps(self, mapList, targetHW):
        # Return B x nScale x numCls x targetH x targetW.
        H0, W0 = int(targetHW[0]), int(targetHW[1])
        funcs = _asList(self.upSampleFuncs, len(mapList), "upSampleFuncs")
        outList = []
        for m, f in zip(mapList, funcs):
            if f is None:
                m2 = F.interpolate(m, size=(H0, W0), mode="bilinear", align_corners=False)
            else:
                m2 = _callResizeFunc(f, m, (H0, W0))
                if m2.size(-2) != H0 or m2.size(-1) != W0:
                    raise ValueError(_t('terminal_custom_upsamplefunc_should_return_map_with_target_h_w_b74b0797'))
            outList.append(m2.unsqueeze(1))
        return torch.cat(outList, dim=1)

    def forward(
        self,
        x,
        mask=None,
        returnEvidence=False,
        returnMap=False,
        upsampleMap=True,
        detachEvidence=False,
    ):
        # default return logits: B x numCls
        # optional evidence:
        #   readout='reassign': B x sum(L_i) x numCls
        #   readout='pool':     B x nScale x numCls
        # optional image maps for BCHW + reassign:
        #   evidenceMapList: list of B x numCls x H_i x W_i
        #   evidenceMap:     B x nScale x numCls x H0 x W0, if upsampleMap=True
        mask = self._checkInput(x, mask)
        targetHW = None
        if self.inputFormat == "BCHW":
            targetHW = (x.size(2), x.size(3))

        feaList, maskList, shapeList = self._makeScales(x, mask)
        logits, evidence, evidenceMask, scaleEvidence = _runLandMarkScales(
            self.LMHead,
            feaList,
            maskList=maskList,
            readout=self.readout,
            evidenceReduce=self.evidenceReduce,
            scaleBalanced=self.scaleBalanced,
        )

        if not returnEvidence and not returnMap:
            return logits

        extra = {
            "readout": self.readout,
            "scaleBalanced": self.scaleBalanced,
            "nScale": len(feaList),
            "shapeList": shapeList,
        }
        extra["evidence"] = evidence.detach() if detachEvidence else evidence
        extra["scaleEvidence"] = scaleEvidence.detach() if detachEvidence else scaleEvidence
        if evidenceMask is not None:
            extra["evidenceMask"] = evidenceMask

        if returnMap:
            if self.inputFormat != "BCHW":
                raise ValueError(_t('terminal_returnmap_true_is_only_available_for_bchw_input_56687746'))
            if self.readout not in {"reassign", "local", "token", "patch"}:
                raise ValueError(_t('terminal_returnmap_true_requires_readout_reassign_35f085b6'))
            mapList = self._evidenceToMapList(extra["evidence"], shapeList)
            extra["evidenceMapList"] = mapList
            if upsampleMap:
                extra["evidenceMap"] = self._upsampleEvidenceMaps(mapList, targetHW)

        return logits, extra


class _CallableModule(nn.Module):
    # Tiny wrapper for plain Python callables so they can live in ModuleList.
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


class HierarchicalAttentionLandMarkClassifier(nn.Module):
    """Stacked attention backbone + LandMark classifier.

    Attention layers are applied sequentially, so this is also a hierarchical
    representation. By default only the last layer is read by the LandMark head.
    If useAllLayers=True, every layer output becomes one scale/layer evidence
    source, similar to CNN stage outputs. Optional downSampleFuncs may reduce
    token count between layers as long as the output remains B x L_i x dimModel.

    scaleBalanced has the same meaning as in HierarchicalCNNLandMarkClassifier:
    for readout='reassign', True gives each selected layer equal weight after
    within-layer reduction, while False treats every token from every layer as
    one vote.

    inputFormat can be 'BLD', 'BF', or 'BCHW'. BF input is first lifted to
    B x F x D. BCHW input is converted to patch tokens by unfold+linear,
    similar to a minimal ViT patch embedding, but without adding CNN stages.
    Attention defaults to sinusoidal positional encoding. The max length is
    posMaxLen; for BF it defaults to F, for BLD to 512, and for BCHW to 4096.
    This class keeps PyTorch's TransformerEncoderLayer, including its FFN,
    and only exposes normFirst to switch pre-norm/post-norm behavior.
    """

    def __init__(
        self,
        dimIn,
        numCls,
        dimModel=128,
        lmDim=128,
        LMNum=32,
        numLayers=2,
        numHeads=4,
        ffDim=None,
        useAllLayers=False,
        layerList=None,
        downSampleFuncs=None,
        shareLMHead=True,
        kernel=None,
        actFunc="softmax",
        actDim="LM",
        readout="pool",
        evidenceReduce="mean",
        scaleBalanced=True,
        pool="mean",
        dropout=0.0,
        useW=True,
        wPerFeature=True,
        topK=None,
        inputFormat="BLD",
        patchSize=16,
        patchStride=None,
        patchPadding=0,
        patchDilation=1,
        liftType="monotonic",
        liftDim=None,
        customLift: Optional[Callable] = None,
        posEncType="sinusoidal",
        posMaxLen=None,
        customPosEnc: Optional[Callable] = None,
        normFirst=True,
        scoreImpl="broadcast",
    ):
        super().__init__()

        self.scoreImpl = str(scoreImpl).lower().strip()
        if self.scoreImpl not in {"broadcast", "matmul"}:
            raise ValueError(_t('terminal_scoreimpl_should_be_broadcast_or_matmul_5e7a1c2d'))

        # Hierarchical attention-based data processing.
        # Layers are stacked sequentially:
        #     x -> attention layer 1 -> attention layer 2 -> ...
        # Selected layer outputs are projected to lmDim and then read by LandMark heads.
        # If downSampleFuncs are provided, they are applied after each attention layer,
        # allowing hierarchical token downsampling as long as the output remains B x L_i x dimModel.
        self.dimIn = int(dimIn)
        self.numCls = int(numCls)
        self.dimModel = int(dimModel)
        self.lmDim = int(lmDim)
        self.LMNum = int(LMNum)
        self.numLayers = int(numLayers)
        self.useAllLayers = bool(useAllLayers)
        self.shareLMHead = bool(shareLMHead)
        self.readout = str(readout).lower().strip()
        self.evidenceReduce = str(evidenceReduce).lower().strip()
        self.scaleBalanced = bool(scaleBalanced)
        self.pool = str(pool).lower().strip()
        self.inputFormat = str(inputFormat).upper().strip()
        self.normFirst = bool(normFirst)

        if self.inputFormat not in {"BF", "BLD", "BCHW"}:
            raise ValueError(_t('terminal_attention_inputformat_should_be_bf_bld_or_bchw_bf507510'))
        if self.numLayers <= 0:
            raise ValueError(_t('terminal_numlayers_should_be_positive_70e8a0b3'))

        # Optional input tokenization before attention.
        # BF:   B x F -> B x F x liftDim -> Linear/Identity -> B x F x dimModel
        # BLD:  B x L x D -> Linear/Identity -> B x L x dimModel
        # BCHW: B x C x H x W -> unfold patches -> Linear(patchDim -> dimModel)
        if self.inputFormat == "BF":
            self.feaLen = self.dimIn
            self.liftDim = int(self.dimModel if liftDim is None else liftDim)
            self.featureLift = FeatureLift(self.feaLen, self.liftDim, liftType=liftType, customLift=customLift)
            inputProjDim = self.liftDim
            self.patchSize = None
            self.patchStride = None
            self.patchPadding = None
            self.patchDilation = None
            self.patchUnfold = None
            self.patchLinear = None

            # Input projection lets user feed any B x L x inputProjDim tensor.
            if inputProjDim == self.dimModel:
                self.inputProj = nn.Identity()
            else:
                self.inputProj = nn.Linear(inputProjDim, self.dimModel)

        elif self.inputFormat == "BLD":
            self.feaLen = None
            self.liftDim = None if liftDim is None else int(liftDim)
            self.featureLift = None
            inputProjDim = self.dimIn
            self.patchSize = None
            self.patchStride = None
            self.patchPadding = None
            self.patchDilation = None
            self.patchUnfold = None
            self.patchLinear = None

            if inputProjDim == self.dimModel:
                self.inputProj = nn.Identity()
            else:
                self.inputProj = nn.Linear(inputProjDim, self.dimModel)

        else:
            # Minimal ViT-like patch tokenizer, explicitly implemented as unfold + linear.
            # No convolutional stage is inserted here. Patch count is checked by PositionalEncoding.
            self.feaLen = None
            self.liftDim = None if liftDim is None else int(liftDim)
            self.featureLift = None
            self.patchSize = _to2tuple(patchSize, "patchSize")
            if patchStride is None:
                self.patchStride = self.patchSize
            else:
                self.patchStride = _to2tuple(patchStride, "patchStride")
            self.patchPadding = _to2tuple(patchPadding, "patchPadding")
            self.patchDilation = _to2tuple(patchDilation, "patchDilation")
            patchDim = self.dimIn * self.patchSize[0] * self.patchSize[1]
            self.patchUnfold = nn.Unfold(
                kernel_size=self.patchSize,
                dilation=self.patchDilation,
                padding=self.patchPadding,
                stride=self.patchStride,
            )
            self.patchLinear = nn.Linear(patchDim, self.dimModel)
            self.inputProj = nn.Identity()

        # Attention should know token order. Default is sinusoidal PE.
        if posEncType is None:
            posEncType = "none"
        if str(posEncType).lower().strip() in {"none", "identity", "no"}:
            self.posMaxLen = None if posMaxLen is None else int(posMaxLen)
        else:
            if posMaxLen is None:
                if self.inputFormat == "BF":
                    posMaxLen = self.feaLen
                elif self.inputFormat == "BCHW":
                    # Patch count depends on image H/W. Use a practical default and let
                    # PositionalEncoding raise if actual patch count is larger.
                    posMaxLen = 4096
                else:
                    posMaxLen = 512
            self.posMaxLen = int(posMaxLen)
        self.posEnc = PositionalEncoding(
            self.dimModel,
            posEncType=posEncType,
            maxLen=self.posMaxLen,
            customPosEnc=customPosEnc,
        )

        if layerList is not None:
            layerList = _asList(layerList, self.numLayers, "layerList")
            self.attLayers = nn.ModuleList(layerList)
        else:
            if ffDim is None:
                ffDim = self.dimModel * 4
            self.attLayers = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d_model=self.dimModel,
                    nhead=int(numHeads),
                    dim_feedforward=int(ffDim),
                    dropout=float(dropout),
                    activation="gelu",
                    batch_first=True,
                    norm_first=self.normFirst,
                )
                for _ in range(self.numLayers)
            ])

        self.downSampleFuncs = nn.ModuleList()
        for f in _asList(downSampleFuncs, self.numLayers, "downSampleFuncs"):
            if f is None:
                self.downSampleFuncs.append(nn.Identity())
            elif isinstance(f, nn.Module):
                self.downSampleFuncs.append(f)
            else:
                self.downSampleFuncs.append(_CallableModule(f))

        # Project selected attention outputs to lmDim.
        self.nScale = self.numLayers if self.useAllLayers else 1
        self.projectors = nn.ModuleList()
        for _ in range(self.nScale):
            if self.dimModel == self.lmDim:
                self.projectors.append(nn.Identity())
            else:
                self.projectors.append(nn.Linear(self.dimModel, self.lmDim))

        if kernel is None:
            # BF is raw numeric feature input, so RBF-like LandMark scoring is a safer default.
            # BLD/BCHW attention representations default to dot, matching attention-style features.
            kernel = "rbf" if self.inputFormat == "BF" else "dot"

        def _makeLMHead():
            return LandMarkLayer3D(
                dimMid=self.lmDim,
                LMNum=self.LMNum,
                dimOut=self.numCls,
                kernel=kernel,
                actFunc=actFunc,
                actDim=actDim,
                pool=self.pool,
                topK=topK,
                useW=useW,
                wPerFeature=wPerFeature,
                dropout=dropout,
                scoreImpl=self.scoreImpl,
            )

        if self.shareLMHead:
            self.LMHead = _makeLMHead()
        else:
            self.LMHead = nn.ModuleList([_makeLMHead() for _ in range(self.nScale)])

    def _checkInput(self, x, mask=None):
        if self.inputFormat == "BF":
            if x.dim() != 2:
                raise ValueError(_t('terminal_attention_bf_input_should_be_b_x_f_got_shape_p0_a0350ca2', p0=f'{tuple(x.shape)}'))
            if x.size(1) != self.dimIn:
                raise ValueError(_t('terminal_x_size_1_should_be_feature_length_dimin_p0_got_p1_0ca0dd1b', p0=f'{self.dimIn}', p1=f'{x.size(1)}'))
            if mask is not None:
                if mask.dim() != 2 or mask.size(0) != x.size(0) or mask.size(1) != x.size(1):
                    raise ValueError(_t('terminal_bf_mask_should_be_b_x_f_f85a4c51'))
                mask = mask.to(device=x.device, dtype=torch.bool)
            return mask

        if self.inputFormat == "BLD":
            if x.dim() != 3:
                raise ValueError(_t('terminal_attention_bld_input_should_be_b_x_l_x_d_got_shape_p0_2872e903', p0=f'{tuple(x.shape)}'))
            if x.size(-1) != self.dimIn:
                raise ValueError(_t('terminal_x_size_1_should_be_dimin_p0_got_p1_fb780352', p0=f'{self.dimIn}', p1=f'{x.size(-1)}'))
            if mask is not None:
                if mask.dim() != 2 or mask.size(0) != x.size(0) or mask.size(1) != x.size(1):
                    raise ValueError(_t('terminal_bld_mask_should_be_b_x_l_c224495b'))
                mask = mask.to(device=x.device, dtype=torch.bool)
            return mask

        # BCHW path: image/feature map is tokenized by unfold+linear.
        if x.dim() != 4:
            raise ValueError(_t('terminal_attention_bchw_input_should_be_b_x_c_x_h_x_w_got_shape_p0_2f1e0f64', p0=f'{tuple(x.shape)}'))
        if x.size(1) != self.dimIn:
            raise ValueError(_t('terminal_x_size_1_should_be_input_channel_dimin_p0_got_p1_a0fa2e61', p0=f'{self.dimIn}', p1=f'{x.size(1)}'))
        if mask is not None:
            if mask.dim() == 4 and mask.size(1) == 1:
                mask = mask[:, 0]
            if mask.dim() != 3 or mask.size(0) != x.size(0) or mask.size(1) != x.size(2) or mask.size(2) != x.size(3):
                raise ValueError(_t('terminal_bchw_mask_should_be_b_x_h_x_w_or_b_x_1_x_h_x_w_f04991c3'))
            mask = mask.to(device=x.device, dtype=torch.bool)
        return mask

    def _patchGridHW(self, H, W):
        # Compute number of unfolded patches along H/W. This mirrors nn.Unfold.
        kH, kW = self.patchSize
        sH, sW = self.patchStride
        pH, pW = self.patchPadding
        dH, dW = self.patchDilation
        outH = (int(H) + 2 * pH - dH * (kH - 1) - 1) // sH + 1
        outW = (int(W) + 2 * pW - dW * (kW - 1) - 1) // sW + 1
        if outH <= 0 or outW <= 0:
            raise ValueError(_t('terminal_patch_settings_produce_empty_patch_grid_check_patchsize_stride_padding_d_f249424d'))
        return outH, outW

    def _makePatchTokens(self, x, mask=None):
        # x: B x C x H x W
        # return h: B x Npatch x dimModel, patchMask: B x Npatch or None
        B, C, H, W = x.shape
        gridH, gridW = self._patchGridHW(H, W)
        patch = self.patchUnfold(x)                               # B x (C*patchH*patchW) x Npatch
        patch = patch.transpose(1, 2).contiguous()                 # B x Npatch x patchDim
        h = self.patchLinear(patch)                                # B x Npatch x dimModel

        if h.size(1) != gridH * gridW:
            raise RuntimeError(_t('terminal_unfold_patch_count_does_not_match_computed_patch_grid_c467d4ca'))

        patchMask = None
        if mask is not None:
            # A patch is considered valid if it contains at least one valid spatial position.
            m = mask.to(dtype=x.dtype).unsqueeze(1)                # B x 1 x H x W
            mPatch = self.patchUnfold(m)                           # B x patchArea x Npatch
            patchMask = (mPatch.sum(1) > 0)                        # B x Npatch
        return h, patchMask, (gridH, gridW)

    def _makeScales(self, x, mask=None):
        # return feaList: selected list of B x L_i x lmDim tensors
        # return maskList: selected list of B x L_i masks
        # BF is first lifted to B x F x liftDim, then treated as BLD with L=F.
        # BCHW is first converted to patch tokens by unfold+linear.
        if self.inputFormat == "BF":
            xSeq = self.featureLift(x)
            h = self.inputProj(xSeq)                               # B x F x dimModel
            curMask = mask
        elif self.inputFormat == "BLD":
            h = self.inputProj(x)                                  # B x L x dimModel
            curMask = mask
        else:
            h, curMask, _ = self._makePatchTokens(x, mask=mask)    # B x Npatch x dimModel

        h = self.posEnc(h, mask=curMask)                           # add PE before first attention layer
        selectedH, selectedMask = [], []

        for i, (layer, down) in enumerate(zip(self.attLayers, self.downSampleFuncs)):
            # Transformer uses src_key_padding_mask where True means padding.
            padMask = None if curMask is None else ~curMask
            h = layer(h, src_key_padding_mask=padMask)             # B x L_i x dimModel
            h = down(h)                                            # optional token downsampling, still B x L_j x dimModel
            if h.dim() != 3 or h.size(-1) != self.dimModel:
                raise ValueError(_t('terminal_attention_downsamplefunc_should_return_b_x_l_x_dimmodel_14307ff3'))
            curMask = _resizeMask1D(curMask, h.size(1))

            if self.useAllLayers:
                selectedH.append(h)
                selectedMask.append(curMask)

        if not self.useAllLayers:
            selectedH = [h]
            selectedMask = [curMask]

        feaList, maskList = [], []
        for i, (hh, mm) in enumerate(zip(selectedH, selectedMask)):
            fea = self.projectors[i](hh)                           # B x L_i x lmDim
            feaList.append(fea)
            maskList.append(mm)
        return feaList, maskList

    def forward(
        self,
        x,
        mask=None,
        returnEvidence=False,
        detachEvidence=False,
    ):
        # default return logits: B x numCls
        # optional evidence:
        #   readout='reassign': B x sum(L_i) x numCls
        #   readout='pool':     B x nScale x numCls
        mask = self._checkInput(x, mask)
        feaList, maskList = self._makeScales(x, mask)
        logits, evidence, evidenceMask, scaleEvidence = _runLandMarkScales(
            self.LMHead,
            feaList,
            maskList=maskList,
            readout=self.readout,
            evidenceReduce=self.evidenceReduce,
            scaleBalanced=self.scaleBalanced,
        )

        if not returnEvidence:
            return logits

        extra = {
            "evidence": evidence.detach() if detachEvidence else evidence,
            "scaleEvidence": scaleEvidence.detach() if detachEvidence else scaleEvidence,
            "readout": self.readout,
            "scaleBalanced": self.scaleBalanced,
            "nScale": len(feaList),
        }
        if evidenceMask is not None:
            extra["evidenceMask"] = evidenceMask
        return logits, extra


# Public short names.
CNNLandMarkClassifier = HierarchicalCNNLandMarkClassifier
AttentionLandMarkClassifier = HierarchicalAttentionLandMarkClassifier


if __name__ == "__main__":
    torch.manual_seed(7)

    # BF lift smoke test
    xBF = torch.randn(4, 12)
    lift = FeatureLift(12, 8, liftType="monotonic")
    zBF = lift(xBF)
    assert zBF.shape == (4, 12, 8)

    pe = PositionalEncoding(8, posEncType="sinusoidal", maxLen=16)
    assert pe(zBF).shape == (4, 12, 8)

    # 3D core smoke test
    x3 = torch.randn(4, 10, 16)
    mask3 = torch.ones(4, 10, dtype=torch.bool)
    mask3[0, -2:] = False
    layer3 = LandMarkLayer3D(16, 8, 3, kernel="dot", actFunc="softmax", actDim="LM", topK=None)
    out3, extra3 = layer3(x3, mask=mask3, returnPool=True, returnReassign=True, returnDetails=True)
    assert out3.shape == (4, 3)
    assert extra3["pooled"].shape == (4, 8)
    assert extra3["reassign"].shape == (4, 10, 3)
    (out3.sum() + layer3.landmarkDiversityLoss()).backward()

    # 4D wrapper smoke test
    x4 = torch.randn(2, 6, 8, 8)
    layer4 = LandMarkLayer4D(6, 5, 4, kernel="cosine", actFunc="identity")
    out4, extra4 = layer4(x4, returnReassign=True, returnDetails=True)
    assert out4.shape == (2, 4)
    assert extra4["reassign"].shape == (2, 4, 8, 8)
    assert extra4["responseMap"].shape == (2, 5, 8, 8)

    # Hierarchical CNN BF smoke test: BF -> BFD -> CNN1D pyramid
    cnn0 = HierarchicalCNNLandMarkClassifier(
        dimIn=12,
        numCls=3,
        channelList=(16, 20),
        filterSizeList=(3, 3),
        lmDim=10,
        LMNum=5,
        inputFormat="BF",
        liftType="monotonic",
        readout="pool",
        shareLMHead=True,
        posEncType="learnable",
        posMaxLen=12,
    )
    logits0, extra0 = cnn0(xBF, returnEvidence=True)
    assert logits0.shape == (4, 3)
    assert extra0["evidence"].shape == (4, 2, 3)

    # Hierarchical CNN BLD smoke test: real pyramid L -> L/2 -> L/4
    cnn1 = HierarchicalCNNLandMarkClassifier(
        dimIn=16,
        numCls=3,
        channelList=(24, 32, 40),
        filterSizeList=(3, 3, 3),
        lmDim=20,
        LMNum=7,
        inputFormat="BLD",
        readout="reassign",
        shareLMHead=True,
    )
    logits1, extra1 = cnn1(x3, mask=mask3, returnEvidence=True)
    assert logits1.shape == (4, 3)
    assert extra1["evidence"].shape[-1] == 3
    assert extra1["nScale"] == 3

    # Hierarchical CNN BCHW smoke test: H/W -> H/2/W/2 -> H/4/W/4
    cnn2 = HierarchicalCNNLandMarkClassifier(
        dimIn=3,
        numCls=4,
        channelList=(8, 12, 16),
        filterSizeList=(3, 3, 3),
        lmDim=10,
        LMNum=6,
        inputFormat="BCHW",
        kernel="cosine",
        readout="reassign",
        shareLMHead=False,
        posEncType="sinusoidal",
        posMaxLen=16 * 16,
    )
    img = torch.randn(2, 3, 16, 16)
    logits2, extra2 = cnn2(img, returnEvidence=True, returnMap=True)
    assert logits2.shape == (2, 4)
    assert extra2["evidence"].shape[-1] == 4
    assert len(extra2["evidenceMapList"]) == 3
    assert extra2["evidenceMap"].shape == (2, 3, 4, 16, 16)

    # Hierarchical attention BLD smoke test with default sinusoidal PE and norm_first=True
    att = HierarchicalAttentionLandMarkClassifier(
        dimIn=16,
        numCls=5,
        dimModel=24,
        lmDim=18,
        LMNum=6,
        numLayers=3,
        numHeads=4,
        useAllLayers=True,
        readout="pool",
        shareLMHead=True,
        posMaxLen=32,
    )
    logitsA, extraA = att(x3, mask=mask3, returnEvidence=True)
    assert logitsA.shape == (4, 5)
    assert extraA["evidence"].shape == (4, 3, 5)

    # Hierarchical attention BF smoke test with norm_first=False compatibility
    attBF = HierarchicalAttentionLandMarkClassifier(
        dimIn=12,
        numCls=4,
        dimModel=16,
        lmDim=12,
        LMNum=5,
        numLayers=2,
        numHeads=4,
        inputFormat="BF",
        liftType="linear_reshape",
        useAllLayers=False,
        readout="reassign",
        normFirst=False,
    )
    logitsBF, extraBF = attBF(xBF, returnEvidence=True)
    assert logitsBF.shape == (4, 4)
    assert extraBF["evidence"].shape[-1] == 4

    # Hierarchical attention BCHW smoke test: unfold+linear patch embedding, no CNN stages.
    attImg = HierarchicalAttentionLandMarkClassifier(
        dimIn=3,
        numCls=6,
        dimModel=24,
        lmDim=16,
        LMNum=5,
        numLayers=2,
        numHeads=4,
        inputFormat="BCHW",
        patchSize=4,
        patchStride=4,
        posMaxLen=64,
        useAllLayers=True,
        readout="reassign",
    )
    imgMask = torch.ones(2, 16, 16, dtype=torch.bool)
    imgMask[0, -4:, :] = False
    logitsImg, extraImg = attImg(img, mask=imgMask, returnEvidence=True)
    assert logitsImg.shape == (2, 6)
    assert extraImg["evidence"].shape == (2, 2 * 16, 6)

    print("Sequence Landmark smoke test passed")
