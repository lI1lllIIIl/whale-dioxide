"""Trajectory-group GRPO objective; imports torch only when actually evaluated."""
import math


def group_advantages(rewards):
    if len(rewards) < 2 or any(not math.isfinite(value) for value in rewards):
        raise ValueError('A group requires at least two finite rewards')
    mean = sum(rewards) / len(rewards)
    variance = sum((value - mean)**2 for value in rewards) / len(rewards)
    if variance <= 1e-12:
        return [0.0] * len(rewards)
    return [(value - mean) / (math.sqrt(variance) + 1e-8) for value in rewards]


def token_loss(new_logprobs, old_logprobs, advantage, clip_range, reference_logprobs=None, beta=0.0):
    import torch
    if new_logprobs.ndim != 1 or new_logprobs.shape != old_logprobs.shape:
        raise ValueError('Expected aligned completion-only token likelihoods')
    if not torch.isfinite(new_logprobs).all() or not torch.isfinite(old_logprobs).all():
        raise ValueError('Nonfinite policy likelihood')
    ratio = (new_logprobs - old_logprobs.detach()).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1-clip_range, 1+clip_range) * advantage)
    loss = -surrogate
    if beta:
        if reference_logprobs is None or reference_logprobs.shape != loss.shape:
            raise ValueError('KL requires aligned reference token likelihoods')
        delta = reference_logprobs.detach() - new_logprobs
        loss = loss + beta * (delta.exp() - delta - 1)
    return loss


def completion_logprobs(model, prompt_ids, completion_ids):
    import torch
    if not prompt_ids or not completion_ids:
        raise ValueError('Empty prompt or completion')
    device = next(model.parameters()).device
    tokens = torch.tensor([prompt_ids + completion_ids], device=device)
    # Retain logits starting with the last prompt position, which predicts the
    # first completion token. Prompt/system/tool tokens have no loss labels.
    logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                   use_cache=False, logits_to_keep=len(completion_ids)+1).logits[0, :-1].float()
    if logits.shape[0] != len(completion_ids):
        raise ValueError('Model does not implement logits_to_keep as required')
    targets = torch.tensor(completion_ids, device=device)
    # Gather before logsumexp avoids materializing a full log-softmax tensor.
    return logits.gather(-1, targets[:, None]).squeeze(-1) - logits.logsumexp(-1)
