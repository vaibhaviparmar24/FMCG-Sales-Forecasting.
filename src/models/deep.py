"""Deep-learning layer (frozen methodology 5, 11.2, 11.3): sample builder, four CPU-sized architectures
(M3 LSTM seq2seq, M4 PatchTST, M5 DCSInformer, M6 TFT) and one resumable training / forecasting loop.

Implemented directly in PyTorch (not neuralforecast) because LSSG (5.0) needs a different input history for every
origin (per-origin causal decomposition), which neuralforecast's window sampler cannot express; one shared loop also
guarantees identical samples, masks and early-stopping rules for every deep model.

Sample = (series, origin t0):
  past target window  weeks t0-51..t0  (M3/M4/TFT-only: input-filled y; M6: g = y - sum S of D(t0); M5: T or R of D(t0))
  past missing flags  weeks t0-51..t0
  past L features     weeks t0-51..t0  (each computed from data <= its week)
  known-future K      target weeks t0+1..t0+12 (calendar, promotion plan, holiday, cat_seasonal_index at t0)
  static              store_id, category_id, store_type, store_state
  label               weeks t0+1..t0+12, NaN where missing class, beyond the fit window F, or beyond week 156
Scaling (R1b): per-window instance normalisation of the past target (mean, sd floored at 1 unit) and of each past
covariate; outputs are de-normalised and the loss is computed on the original unit scale.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_

from src.models.common import H, N_WEEKS, out

W = 52
torch.set_num_threads(2)


# ================================================================================================ samples
class Samples:
    def __init__(self, D: dict, sids, t0s, past, label, base=None, lcols=None, use_K=True, kdrop=(), time_feat=None):
        self.D = D
        self.sid = np.asarray(sids, int)
        self.t0 = np.asarray(t0s, int)
        self.past = np.asarray(past, np.float32)            # [n, W] original scale
        self.label = np.asarray(label, np.float32)          # [n, H] original scale, NaN = masked
        self.base = np.zeros_like(self.label) if base is None else np.asarray(base, np.float32)
        allL = D["lcols"]
        self.lidx = [allL.index(c) for c in (lcols if lcols is not None else allL)]
        kc = [c for c in D["kcols"] if c not in kdrop]
        self.kidx = [D["kcols"].index(c) for c in kc]
        Kt = D["K"][:, self.kidx]
        self.Kn = (Kt - Kt.mean(0)) / (Kt.std(0) + 1e-6)     # calendar / plan constants (not outcome data)
        self.use_hol = "is_holiday" not in kdrop
        self.use_K = use_K
        self.time_feat = time_feat

    def __len__(self):
        return len(self.sid)

    def batch(self, idx):
        D = self.D
        s, t0 = self.sid[idx], self.t0[idx]
        wk = t0[:, None] - W + np.arange(W)                  # columns of weeks t0-51..t0
        p = self.past[idx].copy()
        nan = np.isnan(p)
        if nan.any():
            p[nan] = np.take(np.nanmean(np.where(nan, np.nan, p), axis=1), np.nonzero(nan)[0])
            p = np.nan_to_num(p)
        mu = p.mean(1, keepdims=True)
        sd = np.maximum(p.std(1, keepdims=True), 1.0)
        miss = D["MI"][s[:, None], wk].astype(np.float32)
        Lw = D["L"][s[:, None], wk][:, :, self.lidx]
        lm, ls = np.nanmean(Lw, 1, keepdims=True), np.nanstd(Lw, 1, keepdims=True)
        Ln = np.nan_to_num((Lw - lm) / (ls + 1e-6)).clip(-10, 10)
        fw = np.minimum(t0[:, None] + np.arange(1, H + 1), N_WEEKS) - 1
        fut = [self.Kn[fw]] if self.use_K else []
        if self.use_hol:
            fut.append(D["HOL"][s[:, None], fw][..., None])
        from src.models.common import csi_for
        hh = np.arange(1, H + 1)[None, :].repeat(len(s), 0)
        cs = csi_for(D, np.repeat(s, H), np.repeat(t0, H), hh.ravel()).reshape(len(s), H)
        fut.append(np.nan_to_num(cs - 1.0)[..., None])
        if self.time_feat is not None:
            fut.append(self.time_feat[fw][..., None])
        st = np.stack([D["static"][k][s] for k in ("store_id", "category_id", "store_type", "store_state")], 1)
        tf = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
        b = {"y": tf((p - mu) / sd), "miss": tf(miss), "L": tf(Ln), "fut": tf(np.concatenate(fut, -1)),
             "static": torch.as_tensor(st, dtype=torch.long), "mu": tf(mu), "sd": tf(sd),
             "label": tf(self.label[idx]), "base": tf(self.base[idx])}
        if self.time_feat is not None:
            b["tpast"] = tf(self.time_feat[wk])
        return b


# ================================================================================================ models
def static_emb(card):
    return nn.ModuleList([nn.Embedding(card[k], d) for k, d in (("store_id", 8), ("category_id", 4), ("store_type", 2),
                                                                ("store_state", 3))])


class LSTMSeq2Seq(nn.Module):                            # M3
    def __init__(self, nL, nF, card, hidden=64, layers=2):
        super().__init__()
        self.emb = static_emb(card)
        self.enc = nn.LSTM(2 + nL, hidden, layers, batch_first=True)
        self.dec = nn.LSTM(nF + 17, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, b):
        x = torch.cat([b["y"][..., None], b["miss"][..., None], b["L"]], -1)
        _, (h, c) = self.enc(x)
        e = torch.cat([m(b["static"][:, i]) for i, m in enumerate(self.emb)], -1)
        d = torch.cat([b["fut"], e[:, None, :].expand(-1, H, -1)], -1)
        o, _ = self.dec(d, (h, c))
        return self.head(o).squeeze(-1)


class PatchTST(nn.Module):                               # M4: channel-independent, y only
    def __init__(self, d_model=64, heads=4, layers=2, patch=8, stride=4, dropout=0.1):
        super().__init__()
        self.patch, self.stride = patch, stride
        self.n_patches = (W + stride - patch) // stride + 1      # end replication padding by `stride` -> 13
        self.embed = nn.Linear(patch, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(self.n_patches * d_model, H)

    def patches(self, y):
        y = torch.cat([y, y[:, -1:].expand(-1, self.stride)], 1)
        return y.unfold(1, self.patch, self.stride)

    def forward(self, b):
        z = self.encoder(self.embed(self.patches(b["y"])) + self.pos)
        return self.head(z.flatten(1))


class ProbAttention(nn.Module):
    """Informer ProbSparse self-attention: top-u queries by sparsity measure M(q) get full attention, the rest the
    mean of V (u = factor * ln L)."""
    def __init__(self, d, heads, factor=5, causal=False):
        super().__init__()
        self.h, self.dk, self.factor, self.causal = heads, d // heads, factor, causal
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, xq, xk):
        B, Lq, _ = xq.shape
        Lk = xk.shape[1]
        Q = self.q(xq).view(B, Lq, self.h, self.dk).transpose(1, 2)
        K = self.k(xk).view(B, Lk, self.h, self.dk).transpose(1, 2)
        V = self.v(xk).view(B, Lk, self.h, self.dk).transpose(1, 2)
        u = min(Lq, int(self.factor * math.ceil(math.log(Lq + 1))))
        n_s = min(Lk, int(self.factor * math.ceil(math.log(Lk + 1))))
        samp = torch.randint(Lk, (n_s,)) if self.training else torch.linspace(0, Lk - 1, n_s).long()
        qk_s = Q @ K[:, :, samp].transpose(-1, -2)
        M = qk_s.max(-1).values - qk_s.sum(-1) / Lk
        top = M.topk(u, dim=-1).indices                      # [B, h, u]
        ctx = V.mean(2, keepdim=True).expand(-1, -1, Lq, -1).clone()
        Qr = torch.gather(Q, 2, top[..., None].expand(-1, -1, -1, self.dk))
        sc = Qr @ K.transpose(-1, -2) / math.sqrt(self.dk)
        A = torch.softmax(sc, -1) @ V
        ctx.scatter_(2, top[..., None].expand(-1, -1, -1, self.dk), A)
        return self.o(ctx.transpose(1, 2).reshape(B, Lq, -1))


class DilatedDistil(nn.Module):
    """Distilling layer with dilated causal convolutions (k=2, d=1,2,4) + ELU + max-pool (halves length)."""
    def __init__(self, d, dilations=(1, 2, 4), k=2):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(d, d, k, dilation=dl) for dl in dilations])
        self.pads = [(k - 1) * dl for dl in dilations]
        self.norm = nn.BatchNorm1d(d)
        self.pool = nn.MaxPool1d(3, 2, 1)

    def forward(self, x):
        z = x.transpose(1, 2)
        for conv, p in zip(self.convs, self.pads):
            z = conv(F_.pad(z, (p, 0)))                      # causal: left padding only
        return self.pool(F_.elu(self.norm(z))).transpose(1, 2)


class EncLayer(nn.Module):
    def __init__(self, d, heads, dropout=0.05):
        super().__init__()
        self.att = ProbAttention(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.n1, self.n2, self.dp = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, x):
        x = self.n1(x + self.dp(self.att(x, x)))
        return self.n2(x + self.dp(self.ff(x)))


class DCSInformer(nn.Module):                            # M5 backbone (one network per STL component)
    def __init__(self, nX, d=64, heads=4, enc_layers=2, label_len=26, dilations=(1, 2, 4)):
        super().__init__()
        self.label_len = label_len
        self.emb_e = nn.Conv1d(1 + nX + 1, d, 3, padding=1)  # value + RF-RFE features + time feature
        self.emb_d = nn.Conv1d(1 + 1, d, 3, padding=1)
        self.pos = nn.Parameter(torch.randn(1, W + H, d) * 0.02)
        self.scales = nn.ModuleList()
        for _ in range(3):                                   # multi-scale encoder: full, 1/2, 1/4 (downsampling)
            self.scales.append(nn.ModuleList([m for _ in range(enc_layers)
                                              for m in (EncLayer(d, heads), DilatedDistil(d, dilations))]))
        self.dec_self = ProbAttention(d, heads, causal=True)
        self.dec_cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.dn = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.dff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.proj = nn.Linear(d, 1)

    def forward(self, b):
        tp, tf_ = b["tpast"], b["fut"][..., -1]              # last future channel = time feature
        x = torch.cat([b["y"][..., None], b["L"], tp[..., None]], -1)
        e = self.emb_e(x.transpose(1, 2)).transpose(1, 2) + self.pos[:, :W]
        outs = []
        for k, layers in enumerate(self.scales):
            z = F_.avg_pool1d(e.transpose(1, 2), 2 ** k).transpose(1, 2) if k else e
            for m in layers:
                z = m(z)
            outs.append(z)
        mem = torch.cat(outs, 1)                             # concatenated multi-scale encoder output
        dv = torch.cat([b["y"][:, -self.label_len:], torch.zeros_like(b["y"][:, :H])], 1)
        dt = torch.cat([tp[:, -self.label_len:], tf_], 1)
        z = self.emb_d(torch.stack([dv, dt], 1)).transpose(1, 2) + self.pos[:, W - self.label_len:W + H]
        z = self.dn[0](z + self.dec_self(z, z))
        z = self.dn[1](z + self.dec_cross(z, mem, mem, need_weights=False)[0])
        z = self.dn[2](z + self.dff(z))
        return self.proj(z[:, -H:]).squeeze(-1)


class GRN(nn.Module):
    def __init__(self, d_in, d, d_out=None, d_ctx=0, dropout=0.1):
        super().__init__()
        d_out = d_out or d
        self.l1 = nn.Linear(d_in + d_ctx, d)
        self.l2 = nn.Linear(d, 2 * d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm, self.dp = nn.LayerNorm(d_out), nn.Dropout(dropout)

    def forward(self, x, c=None):
        z = torch.cat([x, c.expand(*x.shape[:-1], c.shape[-1])], -1) if c is not None else x
        z = self.dp(self.l2(F_.elu(self.l1(z))))
        return self.norm(self.skip(x) + F_.glu(z, -1))


class VSN(nn.Module):
    """Variable selection network: per-variable linear embedding, softmax weights from a GRN over all variables
    (conditioned on the static selection context)."""
    def __init__(self, n_vars, d, d_ctx):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(n_vars, d) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n_vars, d))
        self.sel = GRN(n_vars * d, d, n_vars, d_ctx)

    def forward(self, x, c):
        e = x[..., None] * self.emb + self.bias              # [B, T, n, d]
        w = torch.softmax(self.sel(e.flatten(-2), c), -1)    # [B, T, n]
        return (w[..., None] * e).sum(-2), w


class TFT(nn.Module):                                    # M6 backbone (compact Temporal Fusion Transformer)
    def __init__(self, nPast, nFut, card, d=32, heads=4, dropout=0.1, nq=3):
        super().__init__()
        self.semb = nn.ModuleList([nn.Embedding(card[k], d) for k in ("store_id", "category_id", "store_type",
                                                                      "store_state")])
        self.s_vsn = GRN(4 * d, d, 4)
        self.ctx = nn.ModuleList([GRN(d, d) for _ in range(4)])  # selection, enrichment, h0, c0
        self.past_vsn, self.fut_vsn = VSN(nPast, d, d), VSN(nFut, d, d)
        self.enc, self.dec = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True)
        self.gate1, self.norm1 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, d_ctx=d)
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.gate2, self.norm2 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.pff = GRN(d, d)
        self.gate3, self.norm3 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.out = nn.Linear(d, nq)
        mask = torch.triu(torch.ones(W + H, W + H, dtype=torch.bool), 1)
        self.register_buffer("mask", mask)
        self.last_weights = None

    def forward(self, b):
        se = torch.stack([m(b["static"][:, i]) for i, m in enumerate(self.semb)], 1)   # [B, 4, d]
        sw = torch.softmax(self.s_vsn(se.flatten(1)), -1)
        s = (sw[..., None] * se).sum(1)
        cs, ce, ch, cc = (g(s) for g in self.ctx)
        past = torch.cat([b["y"][..., None], b["miss"][..., None], b["L"]], -1)
        xp, wp = self.past_vsn(past, cs[:, None])
        xf, wf = self.fut_vsn(b["fut"], cs[:, None])
        hp, st = self.enc(xp, (ch[None], cc[None]))
        hf, _ = self.dec(xf, st)
        lstm = torch.cat([hp, hf], 1)
        x = torch.cat([xp, xf], 1)
        z = self.norm1(x + F_.glu(self.gate1(lstm), -1))
        e = self.enrich(z, ce[:, None])
        a, aw = self.att(e, e, e, attn_mask=self.mask, need_weights=not self.training, average_attn_weights=True)
        z2 = self.norm2(e + F_.glu(self.gate2(a), -1))
        z3 = self.norm3(z + F_.glu(self.gate3(self.pff(z2)), -1))
        if not self.training:
            self.last_weights = {"static": sw.detach(), "past": wp.detach().mean(1), "future": wf.detach().mean(1)}
        return self.out(z3[:, -H:])                          # [B, H, nq]


# ================================================================================================ training
def quantile_loss(pred, y, mask, qs):
    loss = 0
    for i, q in enumerate(qs):
        e = y - pred[..., i]
        loss = loss + torch.maximum(q * e, (q - 1) * e)
    return (loss * mask).sum() / mask.sum().clamp(min=1) / len(qs)


def predict_batch(model, b, qs=None):
    raw = model(b)
    if qs is None:
        return b["base"] + raw * b["sd"] + b["mu"]
    return b["base"][..., None] + raw * b["sd"][..., None] + b["mu"][..., None]


def loss_fn(model, b, qs=None):
    pred = predict_batch(model, b, qs)
    y, m = torch.nan_to_num(b["label"]), (~torch.isnan(b["label"])).float()
    if qs is None:
        return ((pred - y).abs() * m).sum() / m.sum().clamp(min=1)
    return quantile_loss(pred, y, m, qs)


def evaluate(model, S: Samples, qs=None, bs=1024):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(S), bs):
            b = S.batch(np.arange(i, min(i + bs, len(S))))
            m = (~torch.isnan(b["label"])).float().sum().item()
            tot += loss_fn(model, b, qs).item() * m
            n += m
    return tot / max(n, 1)


def train(name: str, make_model, S_train: Samples, S_val: Samples | None, seed: int, epochs: int | None = None,
          qs=None, max_epochs=50, patience=5, bs=256, lr=1e-3, time_limit_s=None):
    """Resumable training (checkpoint every epoch). With S_val: early stopping (patience) -> best epoch.
    Without S_val: exactly `epochs` epochs (final fit with the epoch count chosen on validation fold 3)."""
    import os
    if os.environ.get("SMOKE"):                              # smoke test: tiny run, separate folder
        from src.models.tasks import subset
        name, max_epochs, epochs = "smoke/" + name, 1, 1
        S_train = subset(S_train, np.arange(min(512, len(S_train))))
        S_val = subset(S_val, np.arange(min(512, len(S_val)))) if S_val is not None else None
    ck = out("..", "models", name, "ckpt.pt")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    st = {"epoch": 0, "best": float("inf"), "best_epoch": 0, "bad": 0, "hist": [], "secs": 0.0}
    if ck.exists():
        z = torch.load(ck, weights_only=False)
        model.load_state_dict(z["model"]); opt.load_state_dict(z["opt"]); st = z["st"]
        torch.set_rng_state(z["rng"])
    n_ep = epochs if S_val is None else max_epochs
    rng = np.random.default_rng(seed)
    t_start = time.time()
    while st["epoch"] < n_ep and (S_val is None or st["bad"] < patience):
        t = time.time()
        model.train()
        perm = rng.permutation(len(S_train)) if st["epoch"] == 0 else np.random.default_rng(seed + st["epoch"]).permutation(len(S_train))
        tl, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            b = S_train.batch(perm[i:i + bs])
            loss = loss_fn(model, b, qs)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item(); nb += 1
        st["epoch"] += 1
        rec = {"epoch": st["epoch"], "train_loss": tl / nb, "seconds": time.time() - t}
        if S_val is not None:
            vl = evaluate(model, S_val, qs)
            rec["val_loss"] = vl
            if vl < st["best"] - 1e-6:
                st["best"], st["best_epoch"], st["bad"] = vl, st["epoch"], 0
                torch.save(model.state_dict(), ck.with_name("best.pt"))
            else:
                st["bad"] += 1
        st["hist"].append(rec)
        st["secs"] += rec["seconds"]
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "st": st, "rng": torch.get_rng_state()}, ck)
        if time_limit_s and time.time() - t_start > time_limit_s:
            break
    done = st["epoch"] >= n_ep or (S_val is not None and st["bad"] >= patience)
    if done and S_val is not None and ck.with_name("best.pt").exists():
        model.load_state_dict(torch.load(ck.with_name("best.pt")))
    if done:
        torch.save(model.state_dict(), ck.with_name("final.pt"))
    json.dump(st, open(ck.with_name("history.json"), "w"), indent=1)
    return model, st, done


def forecast(model, S: Samples, qs=None, bs=1024) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for i in range(0, len(S), bs):
            idx = np.arange(i, min(i + bs, len(S)))
            p = predict_batch(model, S.batch(idx), qs).numpy()
            rows.append(p)
    P = np.concatenate(rows)
    hh = np.tile(np.arange(1, H + 1), len(S))
    df = pd.DataFrame({"sid": np.repeat(S.sid, H), "origin": np.repeat(S.t0, H), "h": hh})
    if qs is None:
        df["yhat_raw"] = P.ravel()
    else:
        for i, q in enumerate(qs):
            df[f"q{int(q * 100)}_raw"] = P[..., i].ravel()
        df["yhat_raw"] = df["q50_raw"]
    return df[df.origin + df.h <= N_WEEKS].reset_index(drop=True)
