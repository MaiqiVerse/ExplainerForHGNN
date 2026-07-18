"""
SeHGNN: Simple and Efficient Heterogeneous Graph Neural Network
Adapted from: Yang et al., AAAI 2023 (https://arxiv.org/abs/2207.02547)

Architecture (matching original):
  1. Feature propagation: parameter-free row-normalized (D^{-1}A)^k
     (Original pre-computes this; we compute inside forward for gradient flow)
  2. Per-meta-path MLP: LinearPerMetapath (3D weight tensor) + LayerNorm + PReLU
  3. Transformer semantic fusion: Q/K/V self-attention with gamma residual
  4. Task MLP classifier

Interface (matching HAN):
  standard_input, custom_forward, fit, save, load, save_attention,
  custom_forward_meta_path_mask, support_multi_features
"""

from .model import BaseModel
from datasets.dataset import NodeClassificationDataset
from .utils import node_classification_support_metrics

import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json


# ============================================================
# Building blocks
# ============================================================

def _xavier_uniform(tensor, gain=1.):
    """Xavier init for 3-D weight tensors (fan_in/out from last two dims)."""
    fan_in, fan_out = tensor.size()[-2:]
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    a = math.sqrt(3.0) * std
    return torch.nn.init._no_grad_uniform_(tensor, -a, a)


class LinearPerMetapath(nn.Module):
    """Batched linear: one weight matrix per meta-path, applied via einsum."""

    def __init__(self, cin, cout, num_metapaths):
        super().__init__()
        self.W = nn.Parameter(torch.randn(num_metapaths, cin, cout))
        self.bias = nn.Parameter(torch.zeros(num_metapaths, cout))
        self.reset_parameters()

    def reset_parameters(self):
        _xavier_uniform(self.W, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(self.bias)

    def forward(self, x):
        # (N, M, cin) -> (N, M, cout)
        return torch.einsum('bmc,mcn->bmn', x, self.W) + self.bias.unsqueeze(0)


class Transformer(nn.Module):
    """
    Transformer semantic fusion (original SeHGNN).

    Q/K project to n_channels//4; V projects to n_channels.
    Multi-head attention with gamma-scaled residual.
    Requires: n_channels % (num_heads * 4) == 0.
    """

    def __init__(self, n_channels, num_heads=1, att_drop=0., act='none'):
        super().__init__()
        self.n_channels = n_channels
        self.num_heads = num_heads
        assert n_channels % (num_heads * 4) == 0

        self.query = nn.Linear(n_channels, n_channels // 4)
        self.key = nn.Linear(n_channels, n_channels // 4)
        self.value = nn.Linear(n_channels, n_channels)
        self.gamma = nn.Parameter(torch.tensor([0.]))
        self.att_drop = nn.Dropout(att_drop)

        if act == 'sigmoid':
            self.act = torch.nn.Sigmoid()
        elif act == 'relu':
            self.act = torch.nn.ReLU()
        elif act == 'leaky_relu':
            self.act = torch.nn.LeakyReLU(0.2)
        else:  # 'none'
            self.act = lambda x: x

        self.reset_parameters()

    def reset_parameters(self):
        for v in self._modules.values():
            if hasattr(v, 'reset_parameters'):
                v.reset_parameters()
        nn.init.zeros_(self.gamma)

    def forward(self, x, mask=None):
        """
        Args:
            x:    (B, M, C)
            mask: (B, M) optional — zero entries suppress those meta-paths
        Returns:
            out:  (B, M, C)
        """
        B, M, C = x.size()
        H = self.num_heads

        q = self.query(x).view(B, M, H, -1).permute(0, 2, 1, 3)  # (B,H,M,d)
        k = self.key(x).view(B, M, H, -1).permute(0, 2, 3, 1)    # (B,H,d,M)
        v = self.value(x).view(B, M, H, -1).permute(0, 2, 1, 3)  # (B,H,M,d)

        logits = self.act(q @ k / math.sqrt(q.size(-1)))  # (B,H,M,M)
        beta = F.softmax(logits, dim=-1)                   # (B,H,M,M)
        beta = self.att_drop(beta)

        if mask is not None:
            beta = beta * mask.view(B, 1, 1, M)
            beta = beta / (beta.sum(-1, keepdim=True) + 1e-12)

        o = self.gamma * (beta @ v)                        # (B,H,M,d)
        out = o.permute(0, 2, 1, 3).reshape(B, M, C) + x  # residual
        return out

    def get_attention(self, x):
        """Return post-softmax beta (B, H, M, M) without modifying x."""
        B, M, C = x.size()
        H = self.num_heads
        q = self.query(x).view(B, M, H, -1).permute(0, 2, 1, 3)
        k = self.key(x).view(B, M, H, -1).permute(0, 2, 3, 1)
        logits = self.act(q @ k / math.sqrt(q.size(-1)))
        return F.softmax(logits, dim=-1)  # (B, H, M, M)


_flat = lambda x: sum(x, [])   # flatten nested list


# ============================================================
# SeHGNN Layer
# ============================================================

class SeHGNNLayer(nn.Module):
    def __init__(self, num_meta_paths, in_size, hidden, n_fp_layers,
                 num_heads, dropout, att_drop, act):
        super().__init__()
        self.num_meta_paths = num_meta_paths

        # --- feature projection ---
        self.feature_projection = nn.Sequential(*(
            [LinearPerMetapath(in_size, hidden, num_meta_paths),
             nn.LayerNorm([num_meta_paths, hidden]),
             nn.PReLU(), nn.Dropout(dropout)]
            + _flat([
                [LinearPerMetapath(hidden, hidden, num_meta_paths),
                 nn.LayerNorm([num_meta_paths, hidden]),
                 nn.PReLU(), nn.Dropout(dropout)]
                for _ in range(n_fp_layers - 1)
            ])
        ))

        # --- semantic fusion ---
        self.semantic_fusion = Transformer(
            hidden, num_heads=num_heads, att_drop=att_drop, act=act)

        # --- concat projection ---
        self.fc_after_concat = nn.Linear(num_meta_paths * hidden, hidden)

    # ---- helpers ----

    @staticmethod
    def _row_normalize(g):
        """D^{-1} A  (row-stochastic)."""
        g = g.coalesce()
        idx, val = g.indices(), g.values().float()
        N = g.size(0)
        deg = torch.zeros(N, device=g.device).scatter_add_(0, idx[0], val)
        deg_inv = deg.pow(-1); deg_inv[deg_inv == float('inf')] = 0
        return torch.sparse_coo_tensor(idx, deg_inv[idx[0]] * val, g.size())

    @staticmethod
    def _propagate(g_norm, h, k):
        for _ in range(k):
            h = torch.spmm(g_norm, h)
        return h

    # ---- forward ----

    def forward(self, gs, h, num_hops=2, mask=None):
        """
        Args:
            gs:       list[sparse] length M
            h:        (N, F) or list[(N, F)] when support_multi_features
            num_hops: propagation depth
            mask:     (N, M) optional meta-path mask for Transformer
        Returns:
            out: (N, hidden)
        """
        # 1) parameter-free propagation per view
        props = []
        for i, g in enumerate(gs):
            g_norm = self._row_normalize(g)
            hi = h[i] if isinstance(h, (list, tuple)) else h
            props.append(self._propagate(g_norm, hi, num_hops))

        x = torch.stack(props, dim=1)          # (N, M, F)

        # 2) per-meta-path MLP
        x = self.feature_projection(x)          # (N, M, hidden)

        # 3) Transformer fusion
        x = self.semantic_fusion(x, mask=mask)   # (N, M, hidden)

        # 4) flatten  (original: .transpose(1,2).reshape)
        B = x.size(0)
        x = x.transpose(1, 2).reshape(B, -1)    # (N, M*hidden)
        return self.fc_after_concat(x)           # (N, hidden)

    def get_transformer_input(self, gs, h, num_hops=2):
        """Run steps 1-2 only; return the tensor that enters the Transformer."""
        props = []
        for i, g in enumerate(gs):
            g_norm = self._row_normalize(g)
            hi = h[i] if isinstance(h, (list, tuple)) else h
            props.append(self._propagate(g_norm, hi, num_hops))
        x = torch.stack(props, dim=1)
        return self.feature_projection(x)  # (N, M, hidden)


# ============================================================
# SeHGNN Model
# ============================================================

class SeHGNN(BaseModel):

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        assert dataset.hetero, "SeHGNN requires heterogeneous graph."
        assert isinstance(dataset, NodeClassificationDataset)
        self.model_name = 'SeHGNN'
        self.dataset_adaptation()
        self.prepare_modules()
        self.to(self.device)
        self.support_multi_features = True

    # ---------- modules ----------

    def prepare_modules(self):
        H = self.config['hidden_units']
        nh = self.config.get('num_heads', 1)
        assert H % (nh * 4) == 0, (
            f"hidden_units={H} must be divisible by num_heads*4={nh * 4}")

        self.num_hops = self.config.get('num_propagation', 2)
        fp = self.config.get('n_fp_layers', 2)
        tp = self.config.get('n_task_layers', 2)
        att_drop = self.config.get('att_drop', 0.)
        act = self.config.get('act', 'none')
        drop = self.config['dropout']

        self.layer = SeHGNNLayer(
            self.num_meta_paths, self.dataset.num_features, H,
            fp, nh, drop, att_drop, act)

        # task MLP  (matches original non-IMDB branch)
        self.predict = nn.Sequential(*(
            [nn.PReLU(), nn.Dropout(drop)]
            + _flat([
                [nn.Linear(H, H), nn.BatchNorm1d(H, affine=False),
                 nn.PReLU(), nn.Dropout(drop)]
                for _ in range(tp - 1)
            ])
            + [nn.Linear(H, self.dataset.num_classes)]
        ))

    # ---------- dataset ----------

    def dataset_adaptation(self):
        self._dataset_adaptation_standard()

    def _dataset_adaptation_standard(self):
        # read the metapaths used
        self.meta_paths = self.config['meta_paths']
        gs = [self._edges_to_metapath_adjacency(meta_path) for meta_path in
              self.meta_paths]
        # covert to torch tensor (originally scipy csr matrix)
        # use torch.sparse_coo_tensor to avoid converting to dense tensor
        tensor_gs = []
        for i in range(len(gs)):
            g = gs[i]
            g = g.tocoo()
            indices = np.vstack((g.row, g.col))
            values = g.data
            tensor_gs.append(
                torch.sparse_coo_tensor(indices, values, g.shape, dtype=torch.float32
                                        ).to(self.device)
                .coalesce())
        self.gs = tensor_gs
        self.features = torch.tensor(self.dataset.node_features).to(self.device).float()
        self.num_meta_paths = len(self.meta_paths)

        self.train_mask = torch.from_numpy(np.array(self.dataset.labels[0])[:, 0]).type(
            torch.long).to(self.device)
        train_target = torch.from_numpy(np.array(self.dataset.labels[0])[:, 1]).type(
            torch.long).to(self.device)
        self.valid_mask = torch.from_numpy(np.array(self.dataset.labels[1])[:, 0]).type(
            torch.long).to(self.device)
        valid_target = torch.from_numpy(np.array(self.dataset.labels[1])[:, 1]).type(
            torch.long).to(self.device)
        self.test_mask = torch.from_numpy(np.array(self.dataset.labels[2])[:, 0]).type(
            torch.long).to(self.device)
        test_target = torch.from_numpy(np.array(self.dataset.labels[2])[:, 1]).type(
            torch.long).to(self.device)
        target_tensor = torch.zeros(len(self.dataset.node_features), dtype=torch.long,
                                    device=self.device)
        target_tensor[self.train_mask] = train_target
        target_tensor[self.valid_mask] = valid_target
        target_tensor[self.test_mask] = test_target
        self.labels = target_tensor

    def _edges_to_metapath_adjacency(self, meta_path):
        edges = self.dataset.edges
        edge_directions = self.dataset.edge_directions

        if len(meta_path) <= 1:
            raise ValueError("Meta path should have at least two node types.")

        if len(meta_path) == 2:
            index = edge_directions['edge_types'].index([meta_path[0], meta_path[1]])
            return edges[index]

        # we need to use the multiplication of adjacency matrices to achieve the metapath
        for i in range(1, len(meta_path)):
            index = edge_directions['edge_types'].index(
                [meta_path[i - 1], meta_path[i]])
            if i == 1:
                adj = edges[index]
            else:
                adj = adj @ edges[index]

        # set the data is 1
        adj.data = np.ones_like(adj.data)

        return adj

    # ---------- forward ----------

    def standard_input(self):
        return self.gs, self.features

    def forward(self):
        g, h = self.standard_input()
        return self.predict(self.layer(g, h, self.num_hops))

    def custom_forward(self, handle_fn):
        g, h = handle_fn(self)
        return self.predict(self.layer(g, h, self.num_hops))

    # ---------- loss ----------

    def loss(self, out):
        return F.cross_entropy(out[self.train_mask], self.labels[self.train_mask])

    def custom_loss(self, out, mask):
        return F.cross_entropy(out[mask], self.labels[mask])

    @staticmethod
    def loss_fn(out, pred):
        return F.cross_entropy(out, pred)

    # ---------- train ----------

    def fit(self):
        opt = torch.optim.Adam(self.parameters(),
                               lr=self.config['lr'],
                               weight_decay=self.config['weight_decay'])
        best_loss, patience = 1e10, 0
        for epoch in range(self.config['num_epochs']):
            self.train()
            logits = self.forward()
            loss = self.loss(logits)
            opt.zero_grad(); loss.backward(); opt.step()
            tl = loss.item()

            self.eval()
            with torch.no_grad():
                logits = self.forward()
                vl = self.custom_loss(logits, self.valid_mask).item()
                _, res = self.evaluate(logits, self.labels, self.valid_mask)

            info = f"Epoch {epoch} | train {tl:.4f} | val {vl:.4f}"
            for m in self.metrics:
                info += f" | {m}: {res[m]:.4f}"
            print(info)

            if vl < best_loss:
                self.temp_state_dict = copy.deepcopy(self.state_dict())
                best_loss, patience = vl, 0
            else:
                patience += 1
            if patience >= self.config['patience']:
                break

        self.load_state_dict(self.temp_state_dict)

    # ---------- eval ----------

    def evaluate(self, logits, labels, mask):
        lc, lbl = logits[mask], labels[mask]
        res = {m: node_classification_support_metrics[m](lc, lbl)
               for m in self.metrics}
        return self.metrics, res

    def get_summary(self):
        self.summary = {}
        _, res = self.evaluate(self.forward(), self.labels, self.test_mask)
        self.summary.update(res)
        if self.config.get('summary_path'):
            self.save_summary()
        return self.summary

    def save_summary(self):
        p = self.config.get('summary_path')
        if p is None: return
        import os; os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f: json.dump(self.summary, f)

    # ---------- attention / MP-AEA ----------

    def get_semantic_attention(self):
        """
        Extract per-node, per-meta-path attention from the Transformer.

        Returns:
            alpha: (N, M)  normalized importance per meta-path per node.

        Derivation:
            beta = softmax(Q K^T / sqrt(d))   shape (N, H, M, M)
            alpha_m = mean_H mean_j beta[:, h, j, m]
            i.e. column-wise mean averaged over heads.
        """
        self.eval()
        with torch.no_grad():
            g, h = self.standard_input()
            x = self.layer.get_transformer_input(g, h, self.num_hops)
            beta = self.layer.semantic_fusion.get_attention(x)  # (N,H,M,M)
            alpha = beta.mean(dim=1).mean(dim=-2)               # (N,M)
            alpha = alpha / (alpha.sum(-1, keepdim=True) + 1e-12)
        return alpha

    def save_attention(self, path=None):
        """
        Save attention in same list-of-tuple structure as HAN:
            [(attention_tensor,)]
        where attention_tensor is (N, M, 1).

        NOTE: This saves the POST-softmax, normalized attention.
              align_grad_attention_SeHGNN.py does NOT rely on this file;
              it calls get_semantic_attention() directly.
              This method exists for compatibility with main_mutiple_times.py
              --save_attention flag and for manual inspection.
        """
        if path is None:
            path = self.config.get('attention_path')
        if path is None:
            return
        import os; os.makedirs(os.path.dirname(path), exist_ok=True)
        alpha = self.get_semantic_attention()           # (N, M)
        torch.save([(alpha.unsqueeze(-1),)], path)      # [(N,M,1)]

    def custom_forward_meta_path_mask(self, input_handle_fn,
                                       meta_path_weight_handle_fn):
        """
        Forward with modified meta-path weighting in the Transformer.

        For SeHGNN, the Transformer natively supports a (B, M) mask that
        zeros out columns of the attention matrix and renormalizes.

        meta_path_weight_handle_fn:
            Receives: (M,) tensor of ones (current uniform reference)
            Returns:  (M,) tensor of weights (0 = suppress, >0 = keep)

        The returned weights become a column-wise mask inside the Transformer.
        This is semantically equivalent to HAN's hook but uses the
        Transformer's native mask mechanism instead of hooking softmax.
        """
        # Build mask from handler
        M = self.num_meta_paths
        device = self.features.device
        ref = torch.ones(M, device=device)
        weights = meta_path_weight_handle_fn(ref)           # (M,)
        N = self.features.size(0)
        mask = weights.unsqueeze(0).expand(N, -1)           # (N, M)

        # Forward with mask injected
        g, h = input_handle_fn(self)
        out = self.layer(g, h, self.num_hops, mask=mask)
        return self.predict(out)

    # ---------- save / load ----------

    def save(self, path=None):
        d = {
            'config': self.config,
            'state_dict': self.state_dict(),
            'metrics': self.metrics,
            'meta_paths': self.meta_paths,
            'num_meta_paths': self.num_meta_paths,
            'model_name': self.model_name,
        }
        if getattr(self, 'summary', None) is not None:
            d['summary'] = self.summary
        if path is None:
            path = self.config['weight_path']
        import os; os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(d, path)

    @classmethod
    def load(cls, path, dataset=None):
        d = torch.load(path)
        model = cls(d['config'], dataset)
        model.load_state_dict(d['state_dict'])
        model.summary = d.get('summary')
        return model

    # ---------- device ----------

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        try:
            self.device = next(self.parameters()).device
        except StopIteration:
            pass
        self.gs = [g.to(self.device) for g in self.gs]
        self.features = self.features.to(self.device)
        self.train_mask = self.train_mask.to(self.device)
        self.valid_mask = self.valid_mask.to(self.device)
        self.test_mask = self.test_mask.to(self.device)
        self.labels = self.labels.to(self.device)