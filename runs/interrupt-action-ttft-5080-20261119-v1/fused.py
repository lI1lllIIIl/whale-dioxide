"""Inference-only kernel substitutions for Qwen3.5 with no cross-frame state."""
import torch
import torch.nn.functional as F
from fla.modules.activations import swiglu
from fla.modules.causal_conv1d import causal_conv1d
from fla.modules.norm.layernorm import rms_norm
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


def install(decoder):
    def conv(x, weight, bias=None, activation=None, **kwargs):
        y, _ = causal_conv1d(x.transpose(1,2), weight, bias, activation=activation)
        return y.transpose(1,2)

    qwen.causal_conv1d_fn = conv
    for module in decoder.modules():
        if isinstance(module, qwen.Qwen3_5RMSNorm):
            weight = 1 + module.weight.float()
            def norm(x, w=weight, eps=module.eps):
                return rms_norm(x, w, None, eps=eps)
            module.forward = norm
        elif isinstance(module, qwen.Qwen3_5MLP):
            packed = torch.cat([module.gate_proj.weight, module.up_proj.weight], dim=0)
            def mlp(x, packed=packed, down=module.down_proj):
                gate, up = F.linear(x, packed).chunk(2,dim=-1)
                return down(swiglu(gate,up))
            module.forward = mlp

