"""
Chunk-wise memory-efficient divergence losses for OPSD.

All loss functions process tokens in chunks to avoid OOM from materializing
full (N, V) float32 probability tensors. With V=152K (Qwen3), a single
(N, V) float32 tensor at N=4096 would be ~2.3 GB.

Supports three divergence types:
  - reverse_kl: KL(p_student || p_teacher) — mode-seeking
  - forward_kl: KL(p_teacher || p_student) — mean-seeking
  - jsd: JSD_beta(p_teacher || p_student) — interpolation of both
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F


def _accumulate_clipped_token_loss(
    token_loss: torch.Tensor,
    loss_sum: torch.Tensor,
    kl_clip_tau: Optional[float],
    n_clipped: int,
    raw_sum: float,
) -> tuple[torch.Tensor, int, float]:
    """Add per-token losses into running sum; optionally cap each token at tau."""
    if kl_clip_tau is not None and kl_clip_tau > 0:
        with torch.no_grad():
            n_clipped += int((token_loss > kl_clip_tau).sum().item())
            raw_sum += float(token_loss.sum().item())
        token_loss = token_loss.clamp(max=kl_clip_tau)
    return loss_sum + token_loss.sum(), n_clipped, raw_sum


def _finalize_mean_loss(
    loss_sum: torch.Tensor,
    n_tokens: int,
    device: torch.device,
    kl_clip_tau: Optional[float],
    n_clipped: int,
    raw_sum: float,
    *,
    weight_sum: Optional[torch.Tensor] = None,
    extra_metrics: Optional[dict] = None,
) -> tuple[torch.Tensor, int, dict]:
    metrics: dict = dict(extra_metrics or {})
    if n_tokens == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), 0, metrics
    if weight_sum is not None and float(weight_sum.item()) < 1e-8:
        return torch.tensor(0.0, device=device, requires_grad=True), 0, metrics
    if kl_clip_tau is not None and kl_clip_tau > 0:
        metrics["opsd/kl_clip_tau"] = float(kl_clip_tau)
        metrics["opsd/kl_clipped_frac"] = float(n_clipped) / n_tokens
        metrics["opsd/kl_mean_unclipped"] = raw_sum / n_tokens
    if weight_sum is not None:
        metrics["opsd/iewd_weight_sum"] = float(weight_sum.item())
        return loss_sum / weight_sum, n_tokens, metrics
    return loss_sum / n_tokens, n_tokens, metrics


def compute_reverse_kl_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    chunk_size: int = 512,
    kl_clip_tau: Optional[float] = None,
) -> tuple[torch.Tensor, int, dict]:
    """Chunk-wise reverse KL: KL(p_student || p_teacher).

    Mode-seeking: student concentrates mass on teacher's high-probability
    tokens, adopting the teacher's concise reasoning style.

    KL(p_S || p_T) = sum_x p_S(x) * [log p_S(x) - log p_T(x)]

    Args:
        teacher_logits: (N, V) from frozen teacher (no grad).
        student_logits: (N, V) from trainable student (with grad).
        chunk_size: Tokens per chunk to bound peak memory.

    Returns:
        (loss, n_tokens, metrics) — mean loss, token count, optional KL-clip stats.
    """
    n_tokens = teacher_logits.shape[0]
    device = student_logits.device
    if n_tokens == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), 0, {}

    teacher_chunks = [c.clone() for c in teacher_logits.split(chunk_size, dim=0)]
    del teacher_logits

    kl_sum = torch.tensor(0.0, device=device)
    n_clipped = 0
    raw_sum = 0.0

    for i, t_chunk in enumerate(teacher_chunks):
        start = i * chunk_size
        end = start + t_chunk.shape[0]

        t_lp = F.log_softmax(t_chunk.float(), dim=-1)
        s_lp = F.log_softmax(student_logits[start:end].float(), dim=-1)
        del t_chunk
        teacher_chunks[i] = None

        kl_tok = F.kl_div(t_lp, s_lp, reduction="none", log_target=True).sum(dim=-1)
        del t_lp, s_lp

        kl_sum, n_clipped, raw_sum = _accumulate_clipped_token_loss(
            kl_tok, kl_sum, kl_clip_tau, n_clipped, raw_sum,
        )
        del kl_tok

    return _finalize_mean_loss(kl_sum, n_tokens, device, kl_clip_tau, n_clipped, raw_sum)


def compute_forward_kl_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    chunk_size: int = 512,
    kl_clip_tau: Optional[float] = None,
    token_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, int, dict]:
    """Chunk-wise forward KL: KL(p_teacher || p_student).

    Mean-seeking: student spreads probability to cover all modes of the
    teacher distribution, avoiding zero probability on teacher-likely tokens.

    KL(p_T || p_S) = sum_x p_T(x) * [log p_T(x) - log p_S(x)]

    Optional ``token_weights`` (IEWD): per-token multipliers; loss is
    sum_t w_t * KL_t / sum_t w_t.

    Args:
        teacher_logits: (N, V) from frozen teacher (no grad).
        student_logits: (N, V) from trainable student (with grad).
        chunk_size: Tokens per chunk.
        token_weights: (N,) non-negative confidence weights (inverse MiLe).

    Returns:
        (loss, n_tokens, metrics) — mean loss, token count, optional KL-clip stats.
    """
    n_tokens = teacher_logits.shape[0]
    device = student_logits.device
    if n_tokens == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), 0, {}

    teacher_chunks = [c.clone() for c in teacher_logits.split(chunk_size, dim=0)]
    del teacher_logits

    kl_sum = torch.tensor(0.0, device=device)
    weight_sum = torch.tensor(0.0, device=device) if token_weights is not None else None
    n_clipped = 0
    raw_sum = 0.0
    use_weights = token_weights is not None

    for i, t_chunk in enumerate(teacher_chunks):
        start = i * chunk_size
        end = start + t_chunk.shape[0]

        t_lp = F.log_softmax(t_chunk.float(), dim=-1)
        s_lp = F.log_softmax(student_logits[start:end].float(), dim=-1)
        del t_chunk
        teacher_chunks[i] = None

        kl_tok = F.kl_div(s_lp, t_lp, reduction="none", log_target=True).sum(dim=-1)
        del t_lp, s_lp

        if use_weights:
            w = token_weights[start:end].to(device=device, dtype=kl_tok.dtype)
            if kl_clip_tau is not None and kl_clip_tau > 0:
                with torch.no_grad():
                    n_clipped += int((kl_tok > kl_clip_tau).sum().item())
                    raw_sum += float(kl_tok.sum().item())
                kl_tok = kl_tok.clamp(max=kl_clip_tau)
            kl_sum = kl_sum + (kl_tok * w).sum()
            weight_sum = weight_sum + w.sum()
        else:
            kl_sum, n_clipped, raw_sum = _accumulate_clipped_token_loss(
                kl_tok, kl_sum, kl_clip_tau, n_clipped, raw_sum,
            )
        del kl_tok

    return _finalize_mean_loss(
        kl_sum, n_tokens, device, kl_clip_tau, n_clipped, raw_sum,
        weight_sum=weight_sum,
    )


def compute_jsd_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    beta: float = 0.5,
    chunk_size: int = 256,
    kl_clip_tau: Optional[float] = None,
) -> tuple[torch.Tensor, int, dict]:
    """Chunk-wise Jensen-Shannon divergence with logsumexp mixture.

    JSD_beta(p_T || p_S) = beta * KL(p_T || m) + (1-beta) * KL(p_S || m)
    where m = beta * p_T + (1-beta) * p_S

    The mixture is computed in log-space via logsumexp to avoid materializing
    explicit probability tensors.

    Args:
        teacher_logits: (N, V) from frozen teacher (no grad).
        student_logits: (N, V) from trainable student (with grad).
        beta: Interpolation weight (0.5 = symmetric JSD).
        chunk_size: Tokens per chunk.

    Returns:
        (loss, n_tokens, metrics) — mean loss, token count, optional KL-clip stats.
    """
    n_tokens = teacher_logits.shape[0]
    device = student_logits.device
    if n_tokens == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), 0, {}

    log_beta = math.log(beta) if beta > 0 else float("-inf")
    log_1m_beta = math.log(1.0 - beta) if beta < 1 else float("-inf")

    teacher_chunks = [c.clone() for c in teacher_logits.split(chunk_size, dim=0)]
    del teacher_logits

    jsd_sum = torch.tensor(0.0, device=device)
    n_clipped = 0
    raw_sum = 0.0

    for i, t_chunk in enumerate(teacher_chunks):
        start = i * chunk_size
        end = start + t_chunk.shape[0]

        t_lp = F.log_softmax(t_chunk.float(), dim=-1)
        s_lp = F.log_softmax(student_logits[start:end].float(), dim=-1)
        del t_chunk
        teacher_chunks[i] = None

        log_m = torch.logsumexp(
            torch.stack([t_lp + log_beta, s_lp + log_1m_beta], dim=0),
            dim=0,
        )

        kl_t = F.kl_div(log_m, t_lp, reduction="none", log_target=True).sum(dim=-1)
        del t_lp
        kl_s = F.kl_div(log_m, s_lp, reduction="none", log_target=True).sum(dim=-1)
        del s_lp, log_m

        jsd_tok = beta * kl_t + (1.0 - beta) * kl_s
        jsd_sum, n_clipped, raw_sum = _accumulate_clipped_token_loss(
            jsd_tok, jsd_sum, kl_clip_tau, n_clipped, raw_sum,
        )
        del kl_t, kl_s, jsd_tok

    return _finalize_mean_loss(jsd_sum, n_tokens, device, kl_clip_tau, n_clipped, raw_sum)


def _compute_per_token_entropy_and_jsd(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    chunk_size: int = 512,
    jsd_topk: int = 0,
    jsd_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute normalized per-token entropy and JSD in chunks.

    Args:
        student_logits: (N, V) student logits.
        teacher_logits: (N, V) teacher logits.
        chunk_size: Tokens per chunk.
        jsd_topk: If > 0, compute JSD only over teacher's top-K logits
            (renormalized). Reduces noise from the long tail of 152K vocab.
        jsd_scale: Multiplier on both normalized entropy and JSD to avoid
            numerical issues.

    Returns:
        (norm_entropy, norm_jsd) — both (N,).
        norm_entropy in [0, jsd_scale], norm_jsd in [0, jsd_scale].
    """
    n_tokens = student_logits.shape[0]
    ln_v = math.log(student_logits.shape[1])
    ln_2 = math.log(2.0)

    entropy_parts = []
    jsd_parts = []

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        s_chunk = student_logits[start:end].float()
        t_chunk = teacher_logits[start:end].float()

        # Normalized entropy (always full-vocab)
        s_lp_full = F.log_softmax(s_chunk, dim=-1)
        s_p_full = s_lp_full.exp()
        ent = -(s_p_full * s_lp_full).sum(dim=-1) / ln_v * jsd_scale
        entropy_parts.append(ent)
        del s_lp_full, s_p_full

        # JSD: top-K or full-vocab
        if jsd_topk > 0 and jsd_topk < s_chunk.shape[-1]:
            # Select teacher's top-K, gather both, renormalize over K
            _, topk_idx = t_chunk.topk(jsd_topk, dim=-1)
            t_topk = t_chunk.gather(-1, topk_idx)
            s_topk = s_chunk.gather(-1, topk_idx)
            t_lp = F.log_softmax(t_topk, dim=-1)
            s_lp = F.log_softmax(s_topk, dim=-1)
            t_p = t_lp.exp()
            s_p = s_lp.exp()
            del topk_idx, t_topk, s_topk
        else:
            s_lp = F.log_softmax(s_chunk, dim=-1)
            t_lp = F.log_softmax(t_chunk, dim=-1)
            s_p = s_lp.exp()
            t_p = t_lp.exp()

        m_p = 0.5 * (s_p + t_p)
        log_m = m_p.clamp(min=1e-8).log()
        jsd = 0.5 * (s_p * (s_lp - log_m)).sum(dim=-1) + \
              0.5 * (t_p * (t_lp - log_m)).sum(dim=-1)
        jsd_parts.append(jsd.clamp(min=0.0) / ln_2 * jsd_scale)

        del s_lp, s_p, t_lp, t_p, s_chunk, t_chunk, m_p, log_m, jsd

    return torch.cat(entropy_parts, dim=0), torch.cat(jsd_parts, dim=0)


def entropy_weighted_sample(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    sample_ratio: float,
    entropy_alpha: float,
    jsd_gamma: float = 0.0,
    jsd_topk: int = 0,
    jsd_scale: float = 1.0,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Sample tokens weighted by normalized entropy^alpha * jsd^gamma.

    Both entropy and JSD are normalized before exponentiation:
      - entropy_norm = entropy / ln(V)        where V = vocab size
      - jsd_norm     = jsd / ln(2) * jsd_scale

    weight(t) = entropy_norm(t)^alpha * jsd_norm(t)^gamma

    Args:
        student_logits: (N, V) student logits for response tokens.
        teacher_logits: (N, V) teacher logits for response tokens.
        sample_ratio: Fraction of tokens to keep (e.g. 0.5 = 50%).
        entropy_alpha: Exponent on normalized student entropy.
        jsd_gamma: Exponent on normalized JSD between student and teacher.
            0.0 disables JSD weighting (pure entropy sampling).
        jsd_topk: If > 0, compute JSD over teacher's top-K logits only.
        jsd_scale: Multiplier on normalized JSD (default 1.0).
        chunk_size: Chunk size for computation.

    Returns:
        (sampled_student_logits, sampled_teacher_logits, sample_info)
        sample_info dict contains per-token stats for logging:
          - norm_entropy: (N,) normalized entropy for all tokens
          - norm_jsd: (N,) normalized JSD for all tokens
          - sampled_indices: (K,) indices of sampled tokens
          - n_total: total token count before sampling
    """
    n_tokens = student_logits.shape[0]
    k = max(1, int(n_tokens * sample_ratio))
    if k >= n_tokens:
        return student_logits, teacher_logits, {}

    with torch.no_grad():
        norm_entropy, norm_jsd = _compute_per_token_entropy_and_jsd(
            student_logits, teacher_logits, chunk_size=chunk_size,
            jsd_topk=jsd_topk, jsd_scale=jsd_scale,
        )

        weights = norm_entropy.clamp(min=1e-8).pow(entropy_alpha)
        if jsd_gamma != 0.0:
            weights = weights * norm_jsd.clamp(min=1e-8).pow(jsd_gamma)

    # Sample without replacement
    indices = torch.multinomial(weights, num_samples=k, replacement=False)
    indices = indices.sort().values  # keep original order for chunk-wise loss

    sample_info = {
        "norm_entropy": norm_entropy,
        "norm_jsd": norm_jsd,
        "sampled_indices": indices,
        "n_total": n_tokens,
    }

    return student_logits[indices], teacher_logits[indices], sample_info


def compute_teacher_token_stats(
    teacher_logits: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token teacher entropy and teacher probability of the actual token.

    Used to distinguish two cases of high teacher entropy:
      A) Student went OOD — teacher entropy high AND p_T(y_t) low
      B) Genuine branch point — teacher entropy high AND p_T(y_t) normal

    Args:
        teacher_logits: (N, V) teacher logits at response positions.
        target_ids: (N,) actual next-token IDs at each response position.
        chunk_size: Chunk size for memory efficiency.

    Returns:
        (teacher_norm_entropy, teacher_token_prob) — both (N,)
        teacher_norm_entropy: H(p_T) / ln(V), normalized to [0, 1].
        teacher_token_prob: p_T(y_t) for the actual next token.
    """
    n_tokens = teacher_logits.shape[0]
    ln_v = math.log(teacher_logits.shape[1])

    entropy_parts = []
    prob_parts = []

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        t_lp = F.log_softmax(teacher_logits[start:end].float(), dim=-1)
        t_p = t_lp.exp()

        # Normalized entropy: H(p_T) / ln(V)
        ent = -(t_p * t_lp).sum(dim=-1) / ln_v
        entropy_parts.append(ent)

        # Teacher probability of actual token: p_T(y_t)
        chunk_target = target_ids[start:end]
        token_prob = t_p.gather(dim=-1, index=chunk_target.unsqueeze(-1)).squeeze(-1)
        prob_parts.append(token_prob)

        del t_lp, t_p

    return torch.cat(entropy_parts), torch.cat(prob_parts)


def compute_inverse_mile_weights(
    teacher_norm_entropy: torch.Tensor,
    teacher_token_prob: torch.Tensor,
    *,
    beta: float = 1.0,
    gamma: float = 1.0,
    weight_floor: float = 0.0,
    weight_cap: float | None = None,
    weight_normalize: bool = True,
) -> torch.Tensor:
    """IEWD weights: focus correction on teacher-confident disagreement tokens.

    Training pulls the student toward the teacher; up-weight positions where the
    teacher is sure but does not endorse the student's on-policy token y_t.

    omega_t = exp(-beta * H_norm) * (1 - p_T(y_t))^gamma, optionally clamped.

    ``weight_normalize`` rescales weights to mean 1.0 so the weighted KL stays on
    the same scale as unweighted forward KL (avoids gradient spikes when only a
    few disagreement tokens dominate ``sum(w)``).
    """
    weights = torch.exp(-float(beta) * teacher_norm_entropy.float())
    if gamma > 0:
        disagreement = (1.0 - teacher_token_prob.float()).clamp(min=0.0, max=1.0)
        weights = weights * disagreement.pow(float(gamma))
    if weight_floor > 0:
        weights = weights.clamp(min=float(weight_floor))
    if weight_cap is not None and float(weight_cap) > 0:
        weights = weights.clamp(max=float(weight_cap))
    if weight_normalize and weights.numel() > 0:
        weights = weights / weights.mean().clamp(min=1e-8)
    return weights


def inverse_mile_weight_metrics(token_weights: torch.Tensor) -> dict:
    """Logging helpers for IEWD token weights."""
    if token_weights.numel() == 0:
        return {}
    w = token_weights.detach().float()
    return {
        "opsd/iewd_weight_mean": float(w.mean().item()),
        "opsd/iewd_weight_min": float(w.min().item()),
        "opsd/iewd_low_weight_frac": float((w < 0.1).float().mean().item()),
    }


LOSS_FN_MAP = {
    "reverse_kl": compute_reverse_kl_loss,
    "forward_kl": compute_forward_kl_loss,
    "jsd": compute_jsd_loss,
}
