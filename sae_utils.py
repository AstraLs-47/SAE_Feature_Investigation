from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def set_reproducibility(seed: int = 42, num_threads: Optional[int] = None) -> Dict[str, Any]:
    """Set random seeds, configure CPU threads, and return environment info."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if num_threads is not None and num_threads > 0:
        torch.set_num_threads(num_threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": device,
        "cpu_threads": torch.get_num_threads(),
        "seed": seed,
    }


def start_resource_tracker() -> Dict[str, Any]:
    """Start wall-clock and memory tracking."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    mem = psutil.Process(os.getpid()).memory_info()
    return {
        "start_time": time.perf_counter(),
        "rss_start_mb": mem.rss / (1024 ** 2),
    }


def stop_resource_tracker(tracker: Dict[str, Any]) -> Dict[str, Any]:
    """Stop tracking and return runtime, CPU threads, and peak memory."""
    elapsed = time.perf_counter() - tracker["start_time"]
    mem = psutil.Process(os.getpid()).memory_info()
    rss_now_mb = mem.rss / (1024 ** 2)
    peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024 ** 2)
    cuda_peak_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cpu_threads": torch.get_num_threads(),
        "runtime_sec": round(elapsed, 2),
        "rss_start_mb": round(tracker["rss_start_mb"], 1),
        "rss_end_mb": round(rss_now_mb, 1),
        "peak_rss_mb": round(peak_wset_mb, 1),
        "cuda_peak_mb": round(cuda_peak_mb, 1),
    }


def load_model_and_sae(
    device: str = "cpu",
    model_name: str = "gpt2",
    sae_release: str = "gpt2-small-res-jb",
    sae_id: str = "blocks.8.hook_resid_pre",
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load GPT-2 Small (TL v3 or v4) and SAELens SAE (both loading styles)."""
    import transformer_lens
    from sae_lens import SAE

    try:
        from transformer_lens import HookedTransformer

        model = HookedTransformer.from_pretrained(model_name, device=device)
        tl_api = "HookedTransformer"
    except ImportError:
        from transformer_lens import TransformerBridge

        model = TransformerBridge.boot_transformers(model_name, device=device)
        model.enable_compatibility_mode()
        tl_api = "TransformerBridge"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg_dict: Dict[str, Any] = {}
    sparsity = None
    try:
        loaded = SAE.from_pretrained(release=sae_release, sae_id=sae_id, device=device)
        if isinstance(loaded, tuple):
            sae = loaded[0]
            if len(loaded) > 1 and isinstance(loaded[1], dict):
                cfg_dict = loaded[1]
            if len(loaded) > 2:
                sparsity = loaded[2]
            loading_style = "tuple_return"
        else:
            sae = loaded
            cfg_dict = getattr(sae.cfg, "__dict__", {}) if hasattr(sae, "cfg") else {}
            loading_style = "direct_return"
    except TypeError:
        sae, cfg_dict, sparsity = SAE.from_pretrained_legacy(
            release=sae_release, sae_id=sae_id, device=device
        )
        loading_style = "legacy_tuple"

    sae.eval()
    for p in sae.parameters():
        p.requires_grad_(False)

    meta = {
        "model_name": model_name,
        "sae_release": sae_release,
        "sae_id": sae_id,
        "loading_style": loading_style,
        "d_model": int(model.cfg.d_model),
        "d_sae": int(sae.W_dec.shape[0]),
        "has_cfg_dict": bool(cfg_dict),
        "has_sparsity": sparsity is not None,
    }
    return model, sae, meta


def sanity_check_model_sae(
    model: Any,
    sae: Any,
    hook_name: str = "blocks.8.hook_resid_pre",
    sample_text: str = "The quick brown fox jumps over the lazy dog.",
) -> Dict[str, Any]:
    """Verify model/SAE dimensions, decoder norms, and reconstruction quality."""
    assert sae.W_dec.shape[1] == model.cfg.d_model, "SAE d_in != model d_model"
    assert sae.W_enc.shape[0] == model.cfg.d_model, "SAE W_enc d_in != model d_model"
    tokens = model.to_tokens(sample_text, prepend_bos=True)
    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens, names_filter=lambda n: n == hook_name)
        acts = cache[hook_name]
        feats = sae.encode(acts)
        recon = sae.decode(feats)
        mse = float(F.mse_loss(recon, acts).item())
        var = float(acts.var().item())
        fvu = mse / max(var, 1e-12)
        dec_norms = sae.W_dec.norm(dim=-1)
    return {
        "d_model": int(model.cfg.d_model),
        "d_sae": int(sae.W_dec.shape[0]),
        "logits_shape": list(logits.shape),
        "recon_mse": round(mse, 5),
        "fvu": round(fvu, 4),
        "mean_l0": round(float((feats > 0).float().sum(dim=-1).mean().item()), 2),
        "dec_norm_min": round(float(dec_norms.min().item()), 4),
        "dec_norm_max": round(float(dec_norms.max().item()), 4),
    }


def validate_dataset(
    model: Any,
    features_spec: Dict[str, Dict[str, Any]],
    prompts_by_feature: Dict[str, List[Dict[str, Any]]],
    unrelated_prompts: List[Dict[str, Any]],
    max_tokens: int = 64,
) -> Dict[str, Any]:
    """Validate token lengths, single-token targets, split counts, and cross-split uniqueness."""
    assert len(unrelated_prompts) == 10, f"Expected 10 unrelated prompts, got {len(unrelated_prompts)}"
    unrelated_texts = [u["prompt"] for u in unrelated_prompts]
    assert len(set(unrelated_texts)) == len(unrelated_texts), "Duplicate unrelated prompts"

    for u in unrelated_prompts:
        toks = model.to_tokens(u["prompt"], prepend_bos=True)[0]
        assert len(toks) <= max_tokens, f"Unrelated prompt exceeds {max_tokens} tokens"

    summary = {}
    for feat_key, spec in features_spec.items():
        t_tok = model.to_tokens(spec["target_token"], prepend_bos=False)[0]
        c_tok = model.to_tokens(spec["contrast_token"], prepend_bos=False)[0]
        assert len(t_tok) == 1, f"{feat_key} target_token {spec['target_token']!r} is not 1 token"
        assert len(c_tok) == 1, f"{feat_key} contrast_token {spec['contrast_token']!r} is not 1 token"
        assert int(t_tok[0]) != int(c_tok[0]), f"{feat_key} target == contrast"

        rows = prompts_by_feature[feat_key]
        dev_rows = [r for r in rows if r["split"] == "dev"]
        test_rows = [r for r in rows if r["split"] == "test"]
        assert len(dev_rows) == 20, f"{feat_key}: expected 20 dev prompts, got {len(dev_rows)}"
        assert len(test_rows) == 20, f"{feat_key}: expected 20 test prompts, got {len(test_rows)}"

        for split_name, split_rows in [("dev", dev_rows), ("test", test_rows)]:
            pair_ids = sorted({r["pair_id"] for r in split_rows})
            assert len(pair_ids) == 10, f"{feat_key} {split_name}: expected 10 pairs, got {len(pair_ids)}"
            for pid in pair_ids:
                p_items = [r for r in split_rows if r["pair_id"] == pid]
                assert len(p_items) == 2, f"{feat_key} {split_name} {pid}: expected 2 items"
                assert {r["label"] for r in p_items} == {0, 1}, f"{feat_key} {split_name} {pid}: missing 0/1 labels"

        test_families = sorted({r["family"] for r in test_rows})
        assert len(test_families) == 2, f"{feat_key}: expected 2 test families, got {test_families}"
        for fam in test_families:
            fam_rows = [r for r in test_rows if r["family"] == fam]
            assert len(fam_rows) == 10, f"{feat_key} {fam}: expected 10 prompts, got {len(fam_rows)}"

        all_texts = [r["prompt"] for r in rows]
        assert len(set(all_texts)) == len(all_texts), f"{feat_key}: duplicate prompts within feature"
        assert set(all_texts).isdisjoint(set(unrelated_texts)), f"{feat_key}: overlap with unrelated"

        max_len = 0
        for r in rows:
            n_tok = len(model.to_tokens(r["prompt"], prepend_bos=True)[0])
            assert n_tok <= max_tokens, f"{feat_key} {r['pair_id']} exceeds {max_tokens} tokens ({n_tok})"
            max_len = max(max_len, n_tok)

        summary[feat_key] = {
            "target_id": int(t_tok[0]),
            "contrast_id": int(c_tok[0]),
            "dev_n": len(dev_rows),
            "test_n": len(test_rows),
            "test_families": test_families,
            "max_tokens": max_len,
        }
    return summary


def _batch_encode_last_pos(
    model: Any,
    sae: Any,
    prompts: List[str],
    hook_name: str = "blocks.8.hook_resid_pre",
    batch_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run model in batches and return (last_act, last_feats, last_logits) at final prompt token."""
    device = model.cfg.device
    acts_list, feats_list, logits_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            toks_list = [model.to_tokens(p, prepend_bos=True)[0] for p in batch_prompts]
            max_l = max(len(t) for t in toks_list)
            pad_id = model.tokenizer.eos_token_id
            padded = torch.full((len(toks_list), max_l), pad_id, dtype=torch.long, device=device)
            last_idx = []
            for j, t in enumerate(toks_list):
                padded[j, : len(t)] = t
                last_idx.append(len(t) - 1)
            logits, cache = model.run_with_cache(padded, names_filter=lambda n: n == hook_name)
            b_idx = torch.arange(len(toks_list), device=device)
            l_idx = torch.tensor(last_idx, device=device)
            last_act = cache[hook_name][b_idx, l_idx, :]
            last_feats = sae.encode(last_act)
            last_logits = logits[b_idx, l_idx, :]
            acts_list.append(last_act.cpu())
            feats_list.append(last_feats.cpu())
            logits_list.append(last_logits.cpu())
    return torch.cat(acts_list, dim=0), torch.cat(feats_list, dim=0), torch.cat(logits_list, dim=0)


def search_candidate_latents(
    model: Any,
    sae: Any,
    dev_rows: List[Dict[str, Any]],
    hook_name: str = "blocks.8.hook_resid_pre",
    top_k: int = 15,
    exclude_ids: Optional[Iterable[int]] = None,
    batch_size: int = 8,
) -> pd.DataFrame:
    """Rank SAE latents on dev pairs by paired separation and AUROC."""
    prompts = [r["prompt"] for r in dev_rows]
    labels = np.array([r["label"] for r in dev_rows])
    _, feats, _ = _batch_encode_last_pos(model, sae, prompts, hook_name=hook_name, batch_size=batch_size)
    feats_np = feats.numpy()

    pos_mask = labels == 1
    neg_mask = labels == 0
    mean_pos = feats_np[pos_mask].mean(axis=0)
    mean_neg = feats_np[neg_mask].mean(axis=0)
    diff = mean_pos - mean_neg
    std_pooled = np.sqrt(0.5 * (feats_np[pos_mask].var(axis=0) + feats_np[neg_mask].var(axis=0)) + 1e-8)
    cohen_d = diff / std_pooled
    active_pos = (feats_np[pos_mask] > 0).mean(axis=0)
    active_neg = (feats_np[neg_mask] > 0).mean(axis=0)

    excluded = set(exclude_ids or [])
    order = np.argsort(-np.abs(cohen_d))
    records = []
    for idx in order:
        idx_int = int(idx)
        if idx_int in excluded:
            continue
        col = feats_np[:, idx_int]
        if col.max() <= 0:
            continue
        auc = float(roc_auc_score(labels, col)) if len(np.unique(col)) > 1 else 0.5
        records.append(
            {
                "latent_id": idx_int,
                "mean_pos": round(float(mean_pos[idx_int]), 4),
                "mean_neg": round(float(mean_neg[idx_int]), 4),
                "diff": round(float(diff[idx_int]), 4),
                "cohen_d": round(float(cohen_d[idx_int]), 4),
                "auroc": round(auc, 4),
                "active_frac_pos": round(float(active_pos[idx_int]), 2),
                "active_frac_neg": round(float(active_neg[idx_int]), 2),
            }
        )
        if len(records) >= top_k:
            break
    return pd.DataFrame(records)


def get_latent_activations(
    model: Any,
    sae: Any,
    prompts: List[str],
    latent_id: int,
    hook_name: str = "blocks.8.hook_resid_pre",
    batch_size: int = 8,
) -> np.ndarray:
    """Return activation of a single latent at the final prompt position."""
    _, feats, _ = _batch_encode_last_pos(model, sae, prompts, hook_name=hook_name, batch_size=batch_size)
    return feats[:, latent_id].numpy()


def get_token_level_activations(
    model: Any,
    sae: Any,
    prompt: str,
    latent_id: int,
    hook_name: str = "blocks.8.hook_resid_pre",
) -> Tuple[List[str], np.ndarray]:
    """Return (token_strings, latent_activations) across all tokens of a single prompt."""
    tokens = model.to_tokens(prompt, prepend_bos=True)
    str_tokens = model.to_str_tokens(tokens[0])
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter=lambda n: n == hook_name)
        feats = sae.encode(cache[hook_name][0])
    return str_tokens, feats[:, latent_id].cpu().numpy()


def run_single_intervention(
    model: Any,
    sae: Any,
    prompt: str,
    latent_id: int,
    target_id: int,
    contrast_id: int,
    condition: str,
    strength: float = 0.0,
    seed: Optional[int] = None,
    hook_name: str = "blocks.8.hook_resid_pre",
    baseline_logits: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Run one prompt under baseline, no_change, ablation, steer, or random_control."""
    tokens = model.to_tokens(prompt, prepend_bos=True)
    pos = tokens.shape[1] - 1
    device = tokens.device

    state: Dict[str, Any] = {"activation": 0.0, "perturbation_norm": 0.0}

    with torch.no_grad():
        if condition == "baseline":
            logits = model(tokens)[0, pos, :]
        else:
            def hook_fn(act: torch.Tensor, hook: Any) -> torch.Tensor:
                x = act[:, pos, :].clone()
                f = sae.encode(x)
                x_hat = sae.decode(f)
                err = x - x_hat
                f_i = f[:, latent_id : latent_id + 1]
                state["activation"] = float(f_i.item())
                w_dec_i = sae.W_dec[latent_id : latent_id + 1, :]
                d_hat = w_dec_i / (w_dec_i.norm(dim=-1, keepdim=True) + 1e-12)

                if condition == "no_change":
                    x_new = x_hat + err
                elif condition == "ablation":
                    contrib = f_i * w_dec_i
                    x_new = x - contrib
                elif condition == "steer":
                    x_new = x + strength * d_hat
                elif condition.startswith("rand_ctrl"):
                    if condition == "rand_ctrl_ablation":
                        target_norm = float((f_i * w_dec_i).norm(dim=-1).item())
                    else:
                        target_norm = abs(float(strength))
                    gen = torch.Generator(device=device).manual_seed(int(seed))
                    r = torch.randn(x.shape, generator=gen, device=device, dtype=x.dtype)
                    r = r / (r.norm(dim=-1, keepdim=True) + 1e-12)
                    x_new = x + target_norm * r
                else:
                    raise ValueError(f"Unknown condition: {condition}")

                state["perturbation_norm"] = float((x_new - x).norm(dim=-1).item())
                out = act.clone()
                out[:, pos, :] = x_new
                return out

            logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, hook_fn)])[0, pos, :]

    if condition == "baseline":
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=lambda n: n == hook_name)
            f = sae.encode(cache[hook_name][:, pos, :])
            state["activation"] = float(f[:, latent_id].item())

    score = float((logits[target_id] - logits[contrast_id]).item())
    pred_id = int(torch.argmax(logits).item())
    kl_val = 0.0
    if baseline_logits is not None:
        p = F.softmax(baseline_logits.float(), dim=-1)
        log_p = F.log_softmax(baseline_logits.float(), dim=-1)
        log_q = F.log_softmax(logits.float(), dim=-1)
        kl_val = float(torch.sum(p * (log_p - log_q)).clamp(min=0.0).item())

    return {
        "logits": logits.detach().cpu(),
        "score": score,
        "pred_id": pred_id,
        "activation": state["activation"],
        "perturbation_norm": state["perturbation_norm"],
        "kl_from_baseline": kl_val,
    }


def _prepare_batch(model: Any, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad prompts and return (padded_tokens, batch_indices, last_token_indices)."""
    device = model.cfg.device
    toks_list = [model.to_tokens(p, prepend_bos=True)[0] for p in prompts]
    max_l = max(len(t) for t in toks_list)
    pad_id = model.tokenizer.eos_token_id
    padded = torch.full((len(toks_list), max_l), pad_id, dtype=torch.long, device=device)
    last_idx = []
    for j, t in enumerate(toks_list):
        padded[j, : len(t)] = t
        last_idx.append(len(t) - 1)
    b_idx = torch.arange(len(toks_list), device=device)
    l_idx = torch.tensor(last_idx, device=device)
    return padded, b_idx, l_idx


def run_batched_intervention(
    model: Any,
    sae: Any,
    prompts: List[str],
    latent_id: int,
    target_id: int,
    contrast_id: int,
    condition: str,
    strength: float = 0.0,
    seed: Optional[int] = None,
    hook_name: str = "blocks.8.hook_resid_pre",
    baseline_logits: Optional[torch.Tensor] = None,
    batch_size: int = 30,
) -> Dict[str, Any]:
    """Run a batch of prompts under baseline, no_change, ablation, steer, or random_control."""
    all_logits, all_acts, all_norms = [], [], []
    w_dec_i = sae.W_dec[latent_id : latent_id + 1, :]
    d_hat = w_dec_i / (w_dec_i.norm(dim=-1, keepdim=True) + 1e-12)

    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i : i + batch_size]
            padded, b_idx, l_idx = _prepare_batch(model, batch_p)
            device = padded.device
            state: Dict[str, Any] = {}

            if condition == "baseline":
                logits_full, cache = model.run_with_cache(padded, names_filter=lambda n: n == hook_name)
                logits = logits_full[b_idx, l_idx, :]
                x = cache[hook_name][b_idx, l_idx, :]
                f = sae.encode(x)
                state["acts"] = f[:, latent_id].detach().cpu()
                state["norms"] = torch.zeros(len(batch_p))
            else:
                def hook_fn(act: torch.Tensor, hook: Any) -> torch.Tensor:
                    x = act[b_idx, l_idx, :].clone()
                    f = sae.encode(x)
                    x_hat = sae.decode(f)
                    err = x - x_hat
                    f_i = f[:, latent_id : latent_id + 1]
                    state["acts"] = f_i.squeeze(-1).detach().cpu()

                    if condition == "no_change":
                        x_new = x_hat + err
                    elif condition == "ablation":
                        x_new = x - f_i * w_dec_i
                    elif condition == "steer":
                        x_new = x + strength * d_hat
                    elif condition.startswith("rand_ctrl"):
                        if condition == "rand_ctrl_ablation":
                            target_norms = (f_i * w_dec_i).norm(dim=-1, keepdim=True)
                        else:
                            target_norms = torch.full((x.shape[0], 1), abs(float(strength)), device=device, dtype=x.dtype)
                        gen = torch.Generator(device=device).manual_seed(int(seed))
                        r = torch.randn(x.shape, generator=gen, device=device, dtype=x.dtype)
                        r = r / (r.norm(dim=-1, keepdim=True) + 1e-12)
                        x_new = x + target_norms * r
                    else:
                        raise ValueError(f"Unknown condition: {condition}")

                    state["norms"] = (x_new - x).norm(dim=-1).detach().cpu()
                    out = act.clone()
                    out[b_idx, l_idx, :] = x_new
                    return out

                logits = model.run_with_hooks(padded, fwd_hooks=[(hook_name, hook_fn)])[b_idx, l_idx, :]

            all_logits.append(logits.detach().cpu())
            all_acts.append(state["acts"])
            all_norms.append(state["norms"])

    logits_cat = torch.cat(all_logits, dim=0)
    acts_np = torch.cat(all_acts, dim=0).numpy()
    norms_np = torch.cat(all_norms, dim=0).numpy()
    scores_np = (logits_cat[:, target_id] - logits_cat[:, contrast_id]).numpy()
    preds_np = torch.argmax(logits_cat, dim=-1).numpy()

    kl_np = np.zeros(len(prompts), dtype=float)
    if baseline_logits is not None:
        p = F.softmax(baseline_logits.float(), dim=-1)
        log_p = F.log_softmax(baseline_logits.float(), dim=-1)
        log_q = F.log_softmax(logits_cat.float(), dim=-1)
        kl_np = torch.sum(p * (log_p - log_q), dim=-1).clamp(min=0.0).numpy()

    return {
        "logits": logits_cat,
        "scores": scores_np,
        "preds": preds_np,
        "activations": acts_np,
        "perturbation_norms": norms_np,
        "kl_from_baseline": kl_np,
    }


def dose_response_on_dev(
    model: Any,
    sae: Any,
    dev_rows: List[Dict[str, Any]],
    latent_id: int,
    target_id: int,
    contrast_id: int,
    strengths: List[float],
    hook_name: str = "blocks.8.hook_resid_pre",
) -> pd.DataFrame:
    """Evaluate steering strengths vs seed-0 random control on dev prompts."""
    prompts = [r["prompt"] for r in dev_rows]
    base = run_batched_intervention(
        model, sae, prompts, latent_id, target_id, contrast_id, "baseline", hook_name=hook_name
    )
    base_scores = base["scores"]

    records = []
    for s in strengths:
        res_s = run_batched_intervention(
            model, sae, prompts, latent_id, target_id, contrast_id, "steer", strength=s, hook_name=hook_name
        )
        res_c = run_batched_intervention(
            model, sae, prompts, latent_id, target_id, contrast_id, "rand_ctrl_steer", strength=s, seed=0, hook_name=hook_name
        )
        steer_effects = res_s["scores"] - base_scores
        ctrl_effects = res_c["scores"] - base_scores
        records.append(
            {
                "strength": s,
                "mean_effect": float(np.mean(steer_effects)),
                "se_effect": float(np.std(steer_effects, ddof=1) / np.sqrt(len(steer_effects))),
                "ctrl_mean_effect": float(np.mean(ctrl_effects)),
                "net_over_ctrl": float(np.mean(steer_effects) - np.mean(ctrl_effects)),
            }
        )
    return pd.DataFrame(records)


def save_frozen_config(config: Dict[str, Any], path: str | Path = "frozen_config.json") -> Path:
    """Serialize frozen configuration with prompt digest before test evaluation."""
    p = Path(path)
    p.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return p


def require_frozen_config(path: str | Path = "frozen_config.json") -> Dict[str, Any]:
    """Guard ensuring test evaluation only runs after frozen_config.json exists."""
    p = Path(path)
    assert p.exists(), f"Frozen config guard failed: {p} does not exist!"
    return json.loads(p.read_text(encoding="utf-8"))


def prompt_hash(rows: List[Dict[str, Any]]) -> str:
    """Compute stable SHA256 digest of prompt definitions."""
    payload = json.dumps(rows, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def run_feature_interventions(
    model: Any,
    sae: Any,
    feat_key: str,
    spec: Dict[str, Any],
    test_rows: List[Dict[str, Any]],
    unrelated_rows: List[Dict[str, Any]],
    hook_name: str = "blocks.8.hook_resid_pre",
    no_change_tol: float = 1e-3,
) -> Tuple[pd.DataFrame, float]:
    """Run all required conditions on held-out test and unrelated prompts for one feature."""
    latent_id = int(spec["latent_id"])
    target_id = int(spec["target_id"])
    contrast_id = int(spec["contrast_id"])
    s = float(spec["strength_s"])
    seeds = [0, 1, 2]

    combined_prompts = [dict(r, is_unrelated=False) for r in test_rows] + [
        dict(r, is_unrelated=True) for r in unrelated_rows
    ]
    prompt_texts = [r["prompt"] for r in combined_prompts]

    base = run_batched_intervention(
        model, sae, prompt_texts, latent_id, target_id, contrast_id, "baseline", hook_name=hook_name
    )
    base_logits = base["logits"]
    base_scores = base["scores"]
    base_preds = base["preds"]

    conditions_to_run = [
        ("baseline", 0.0, None),
        ("no_change", 0.0, None),
        ("ablation", 0.0, None),
        ("steer_s", s, None),
        ("steer_2s", 2.0 * s, None),
    ]
    for seed in seeds:
        conditions_to_run.append(("rand_ctrl_ablation", 0.0, seed))
        conditions_to_run.append(("rand_ctrl_s", s, seed))
        conditions_to_run.append(("rand_ctrl_2s", 2.0 * s, seed))

    all_rows = []
    max_no_change_diff = 0.0
    ablation_norms = None

    for cond_label, strength, seed in conditions_to_run:
        if cond_label == "baseline":
            res = base
        else:
            internal_cond = (
                "steer"
                if cond_label in ("steer_s", "steer_2s")
                else ("rand_ctrl_steer" if cond_label in ("rand_ctrl_s", "rand_ctrl_2s") else cond_label)
            )
            res = run_batched_intervention(
                model,
                sae,
                prompt_texts,
                latent_id,
                target_id,
                contrast_id,
                internal_cond,
                strength=strength,
                seed=seed,
                hook_name=hook_name,
                baseline_logits=base_logits,
            )

        if cond_label == "no_change":
            diff_nc = float(np.max(np.abs(res["scores"] - base_scores)))
            max_no_change_diff = max(max_no_change_diff, diff_nc)
            assert diff_nc <= no_change_tol, f"No-change exceeded tol: {diff_nc} > {no_change_tol}"

        if cond_label == "ablation":
            ablation_norms = res["perturbation_norms"]
        elif cond_label == "rand_ctrl_ablation" and ablation_norms is not None:
            assert np.allclose(res["perturbation_norms"], ablation_norms, atol=1e-4), "Ablation norm mismatch"
        elif cond_label in ("rand_ctrl_s", "rand_ctrl_2s"):
            assert np.allclose(res["perturbation_norms"], abs(strength), atol=1e-4), "Steering norm mismatch"

        for idx, row in enumerate(combined_prompts):
            all_rows.append(
                {
                    "feature": feat_key,
                    "latent_id": latent_id,
                    "split": row.get("split", "unrelated"),
                    "family": row.get("family", "unrelated"),
                    "pair_id": row.get("pair_id", row.get("id", "unrel")),
                    "label": row.get("label", -1),
                    "is_unrelated": row["is_unrelated"],
                    "prompt": row["prompt"],
                    "target_id": target_id,
                    "contrast_id": contrast_id,
                    "condition": cond_label,
                    "activation": float(res["activations"][idx]),
                    "strength": strength,
                    "perturbation_norm": float(res["perturbation_norms"][idx]),
                    "seed": -1 if seed is None else int(seed),
                    "score": float(res["scores"][idx]),
                    "effect": float(res["scores"][idx] - base_scores[idx]),
                    "pred_id": int(res["preds"][idx]),
                    "pred_changed": int(res["preds"][idx] != base_preds[idx]),
                    "kl_from_baseline": float(res["kl_from_baseline"][idx]),
                }
            )

    return pd.DataFrame(all_rows), max_no_change_diff


def bootstrap_paired_ci(
    df_feat: pd.DataFrame,
    condition: str,
    label_filter: Optional[int] = None,
    family_filter: Optional[str] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean and 95% bootstrap CI resampling intact pairs with all conditions together."""
    sub = df_feat[~df_feat["is_unrelated"]].copy()
    if label_filter is not None:
        sub = sub[sub["label"] == label_filter]
    if family_filter is not None:
        sub = sub[sub["family"] == family_filter]

    cond_df = sub[sub["condition"] == condition].groupby("pair_id")["effect"].mean()
    pairs = cond_df.index.to_numpy()
    vals = cond_df.to_numpy()
    if len(vals) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_pairs": 0}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, len(pairs), size=len(pairs))
        boot_means[b] = vals[idx].mean()

    return {
        "mean": float(vals.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "n_pairs": int(len(pairs)),
    }


def bootstrap_net_vs_ctrl_ci(
    df_feat: pd.DataFrame,
    condition: str,
    ctrl_condition: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap (feature effect - mean random-control effect) resampling intact pairs."""
    sub = df_feat[~df_feat["is_unrelated"]]
    f_pair = sub[sub["condition"] == condition].groupby("pair_id")["effect"].mean()
    c_pair = sub[sub["condition"] == ctrl_condition].groupby("pair_id")["effect"].mean()
    common = f_pair.index.intersection(c_pair.index)
    diff_vals = (f_pair.loc[common] - c_pair.loc[common]).to_numpy()

    rng = np.random.default_rng(seed)
    boot = np.array([diff_vals[rng.integers(0, len(diff_vals), size=len(diff_vals))].mean() for _ in range(n_boot)])
    return {
        "mean": float(diff_vals.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
    }


def lexical_cue_auroc(prompts: List[str], labels: List[int], cue_words: List[str]) -> float:
    """Compute AUROC of a simple lexical cue-word presence baseline."""
    scores = [1 if any(c.lower() in p.lower() for c in cue_words) else 0 for p in prompts]
    if len(set(scores)) < 2:
        return 0.5
    return float(roc_auc_score(labels, scores))


def setup_plot_style() -> None:
    """Set consistent matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )


setup_plot_style()
