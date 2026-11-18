"""Trajectory-group GRPO objective; imports torch only when actually evaluated."""
import math

PPO_CREDIT_VERSION = 'tool-decision-ppo-v2'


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


def completion_statistics(model, prompt_ids, completion_ids, value_head=None):
    import torch
    if not prompt_ids or not completion_ids:
        raise ValueError('Empty prompt or completion')
    device = next(model.parameters()).device
    tokens = torch.tensor([prompt_ids + completion_ids], device=device)
    # Retain logits starting with the last prompt position, which predicts the
    # first completion token. Prompt/system/tool tokens have no loss labels.
    captured = []
    handle = None
    if value_head is not None:
        # Capture only the final hidden states actually passed to lm_head. Asking
        # for output_hidden_states would retain every layer on the GPU.
        def capture(module, inputs):
            hidden = inputs[0][:, -(len(completion_ids)+1):]
            # First retained hidden state is the last prompt token, before
            # any token of this complete tool decision has been generated.
            captured.append(value_head(hidden[:, :1].float())[0, 0, 0])
        handle = model.get_output_embeddings().register_forward_pre_hook(capture)
    try:
        logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                       use_cache=False, logits_to_keep=len(completion_ids)+1).logits[0, :-1].float()
    finally:
        if handle is not None: handle.remove()
    if logits.shape[0] != len(completion_ids):
        raise ValueError('Model does not implement logits_to_keep as required')
    targets = torch.tensor(completion_ids, device=device)
    # Gather before logsumexp avoids materializing a full log-softmax tensor.
    logprobs = logits.gather(-1, targets[:, None]).squeeze(-1) - logits.logsumexp(-1)
    values = None
    if value_head is not None:
        if len(captured) != 1 or captured[0].ndim != 0:
            raise ValueError('Output embedding hook did not supply one pre-decision value')
        values = captured[0]
    return logprobs, values


def completion_logprobs(model, prompt_ids, completion_ids):
    return completion_statistics(model, prompt_ids, completion_ids)[0]


def completion_statistics_batch(model, prompts, completions, value_head=None):
    """Score independent saved decisions together, with left padding excluded."""
    import torch
    if len(prompts) != len(completions) or not prompts or any(not p or not c for p, c in zip(prompts, completions)):
        raise ValueError('Expected aligned nonempty prompts and completions')
    device = next(model.parameters()).device
    lengths = [len(p)+len(c) for p, c in zip(prompts, completions)]
    width = max(lengths)
    tokens = torch.tensor([[0]*(width-length)+p+c for p, c, length in zip(prompts, completions, lengths)], device=device)
    mask = torch.tensor([[0]*(width-length)+[1]*length for length in lengths], device=device)
    positions = (mask.cumsum(-1)-1).clamp_min(0)
    keep = max(map(len, completions))+1
    # All sequences end at the same position. Each row's final prompt position
    # is therefore keep - completion_length - 1 in the retained hidden states.
    starts = [keep-len(c)-1 for c in completions]
    captured = []
    handle = None
    if value_head is not None:
        def capture(module, inputs):
            hidden = inputs[0][:, -keep:]
            rows = torch.arange(len(prompts), device=device)
            captured.append(value_head(hidden[rows, starts].float()).squeeze(-1))
        handle = model.get_output_embeddings().register_forward_pre_hook(capture)
    try:
        logits = model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                       use_cache=False, logits_to_keep=keep).logits
    finally:
        if handle is not None: handle.remove()
    if logits.shape[:2] != (len(prompts), keep):
        raise ValueError('Model does not implement logits_to_keep as required')
    if value_head is not None and (len(captured) != 1 or captured[0].shape != (len(prompts),)):
        raise ValueError('Output embedding hook did not supply one pre-decision value per row')
    result = []
    for row, (completion, start) in enumerate(zip(completions, starts)):
        selected = logits[row, start:start+len(completion)].float()
        targets = torch.tensor(completion, device=device)
        logprobs = selected.gather(-1, targets[:, None]).squeeze(-1) - selected.logsumexp(-1)
        result.append((logprobs, captured[0][row] if value_head is not None else None))
    return result


def generalized_advantages(rewards, values, gamma, lam, bootstrap=0.0):
    """GAE over complete tool decisions; callers supply a valid boundary value."""
    if not rewards or len(rewards) != len(values) or any(not math.isfinite(v) for v in [*rewards, *values, bootstrap]):
        raise ValueError('Expected aligned finite rewards/values')
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError('Invalid GAE discount')
    advantages = [0.0] * len(rewards)
    next_value, gae = bootstrap, 0.0
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * next_value - values[index]
        gae = delta + gamma * lam * gae
        advantages[index] = gae
        next_value = values[index]
    return advantages, [a + v for a, v in zip(advantages, values)]


def clipped_value_loss(values, old_values, returns, clip_range):
    import torch
    if values.ndim != 1 or values.shape != old_values.shape or values.shape != returns.shape:
        raise ValueError('Expected aligned token values and returns')
    clipped = old_values.detach() + (values - old_values.detach()).clamp(-clip_range, clip_range)
    return .5 * torch.maximum((values-returns.detach()).square(), (clipped-returns.detach()).square())
