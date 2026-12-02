"""Explicit device resolution; no silent GPU -> CPU fallback."""
import torch


def resolve(name):
    available = {'cpu': True, 'cuda': torch.cuda.is_available(), 'xpu': hasattr(torch, 'xpu') and torch.xpu.is_available()}
    if name == 'auto':
        name = next(k for k in ('xpu', 'cuda', 'cpu') if available[k])
    if name not in available or not available[name]:
        raise RuntimeError(f'{name} unavailable: {available}')
    return torch.device(name)


def synchronize(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)
    elif device.type == 'xpu': torch.xpu.synchronize(device)


def describe(device):
    name = torch.cuda.get_device_name(device) if device.type == 'cuda' else torch.xpu.get_device_name(device) if device.type == 'xpu' else 'CPU'
    return {'device': str(device), 'device_name': name, 'torch': torch.__version__, 'threads': torch.get_num_threads()}
