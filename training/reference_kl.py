"""Exact forward KL on saved completion prefixes, against frozen initial LoRA."""
import torch
import torch.nn.functional as F


def completion_logits(model, prompt, completion, device):
    tokens = torch.tensor([prompt + completion], dtype=torch.long, device=device)
    return model(input_ids=tokens, use_cache=False,
                 logits_to_keep=len(completion) + 1).logits[0, :-1]


def forward_kl(policy_logits, reference_logits):
    """Mean over completion tokens of KL(policy || reference), full vocabulary."""
    p = F.log_softmax(policy_logits.float(), dim=-1)
    q = F.log_softmax(reference_logits.detach().float(), dim=-1)
    return (p.exp() * (p - q)).sum(-1).mean()


def anchored_completion_loss(model, prompt, completion, device, named_trainable,
                             initial_weights, coefficient):
    # Reference uses the ORIGINAL adapter, not the bare pretrained base.
    # Swap before the policy forward so checkpoint recomputation and backward
    # always see current weights. Previous accumulated gradients are untouched.
    was_training = model.training
    current = {n: p.detach().clone() for n, p in named_trainable}
    try:
        model.eval()
        with torch.no_grad():
            for n, p in named_trainable:
                p.copy_(initial_weights[n])
            reference = completion_logits(model, prompt, completion, device).detach().cpu()
    finally:
        with torch.no_grad():
            for n, p in named_trainable:
                p.copy_(current[n])
        model.train(was_training)
    del current
    policy = completion_logits(model, prompt, completion, device)
    labels = torch.tensor(completion, dtype=torch.long, device=device)
    # Chunk the vocabulary distributions by token to limit temporary fp32 memory.
    nll = policy.new_zeros((), dtype=torch.float32)
    kl = policy.new_zeros((), dtype=torch.float32)
    for start in range(0, len(completion), 16):
        end = min(start + 16, len(completion))
        logits = policy[start:end]
        nll = nll + F.cross_entropy(logits.float(), labels[start:end], reduction='sum') / len(completion)
        kl = kl + forward_kl(logits, reference[start:end].to(device)) * ((end-start) / len(completion))
    return nll + coefficient * kl, nll.detach(), kl.detach()
