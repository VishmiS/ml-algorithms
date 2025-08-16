import torch.nn as nn
import json
import numpy as np
from torchvision import models

# Download pretrained ResNet-18
resnet18 = models.resnet18(pretrained=True)
resnet18.eval()

def to_pair(x):
    return (x, x) if isinstance(x, int) else tuple(x)

arch = []
for name, module in resnet18.named_modules():
    if isinstance(module, nn.Conv2d):
        arch.append({
            'type': 'Conv2D',
            'name': name,
            'in_channels': module.in_channels,
            'out_channels': module.out_channels,
            'kernel_size': list(to_pair(module.kernel_size)),
            'stride':      list(to_pair(module.stride)),
            'padding':     list(to_pair(module.padding)),
        })
    elif isinstance(module, nn.BatchNorm2d):
        arch.append({
            'type': 'BatchNorm2D',
            'name': name,
            'num_features': module.num_features
        })
    elif isinstance(module, nn.ReLU):
        arch.append({
            'type': 'ReLU',
            'name': name
        })
    elif isinstance(module, nn.MaxPool2d):
        arch.append({
            'type': 'MaxPool2D',
            'name': name,
            'kernel_size': list(to_pair(module.kernel_size)),
            'stride':      list(to_pair(module.stride)),
            'padding':     list(to_pair(module.padding if hasattr(module, 'padding') else 0)),
        })
    # (Optionally skip other nn.Modules like nn.Sequential, residual blocks, etc.)

# Finally, add the global pooling and dense head
arch += [
    {'type': 'GlobalAvgPool2D', 'name': 'avgpool'},
    {'type': 'Flatten',       'name': 'flatten'},
    {'type': 'Dense',         'name': 'fc', 'in_features': resnet18.fc.in_features, 'out_features': resnet18.fc.out_features}
]

# Save it out
with open('base_model_architecture.json', 'w') as f:
    json.dump(arch, f, indent=2)

# Export weights
params = {k: v.cpu().numpy() for k, v in resnet18.state_dict().items()}
np.savez('base_model_parameters.npz', **params)

print("Export complete!")