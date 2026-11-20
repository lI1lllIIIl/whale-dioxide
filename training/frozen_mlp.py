"""Stream frozen BF16 decoder MLP weights to the GPU during LoRA training."""
import torch
from torch import nn
from torch.nn import functional as F


class _FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, bias):
        ctx.save_for_backward(weight)
        return F.linear(inputs, weight.to(inputs.device, non_blocking=True), bias)

    @staticmethod
    def backward(ctx, output_gradient):
        (weight,) = ctx.saved_tensors
        return output_gradient.matmul(weight.to(output_gradient.device, non_blocking=True)), None, None


class _HostLinear(nn.Linear):
    def __init__(self, linear):
        nn.Module.__init__(self)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().cpu().pin_memory(), requires_grad=False)
        self.bias = linear.bias

    def forward(self, inputs):
        return _FrozenProjection.apply(inputs, self.weight, self.bias)


def offload_frozen_mlp(model):
    """Keep LoRA and all matrix multiplications on the accelerator."""
    projections = [(name, module) for name, module in model.named_modules()
                   if '.mlp.' in name and type(module) is nn.Linear
                   and not any(parameter.requires_grad for parameter in module.parameters())]
    if not projections:
        raise ValueError('No frozen decoder MLP linear weights to offload')
    size = 0
    for name, module in projections:
        parent, _, attr = name.rpartition('.')
        setattr(model.get_submodule(parent), attr, _HostLinear(module))
        size += module.weight.numel() * module.weight.element_size()
    return size
