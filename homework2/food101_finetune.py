# c9f5d0e2-6d4a-4c8f-9f3a-8d5f7e9f4c0b
# Fine-Tune CNN on Food-101 Dataset

import pickle
import os
import json
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from torchvision import models
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms

from mlab.neural_networks._cnn import CNNClassifier
from mlab.neural_networks.layers import (
    ConvLayer,
    BatchNormLayer,
    ReLULayer,
    PoolingLayer,
    FlattenLayer,
    GlobalAvgPool2D,
    DropoutLayer,
    ModularLinearLayer
)


def load_frozen_backbone(arch_path, weights_path):
    with open(arch_path, 'r') as f:
        arch = json.load(f)

    params = np.load(weights_path)

    layers = []

    for spec in arch:
        typ = spec['type']

        # Skip residual downsample layers for sequential model compatibility
        if typ == 'Conv2D' and 'downsample' in spec['name']:
            print(f"Skipping residual-branch layer {spec['name']}")
            continue

        if typ == 'Conv2D':
            layer = ConvLayer(
                in_channels=spec['in_channels'],
                out_channels=spec['out_channels'],
                kernel_size=tuple(spec['kernel_size']),
                stride=tuple(spec['stride']),
                padding='same',
                rng=np.random.RandomState(42)
            )
            layer.name = spec['name']
            w_name = spec['name'] + '.weight'
            b_name = spec['name'] + '.bias'
            W = params[w_name]
            # Transpose PyTorch [out, in, kh, kw] to [kh, kw, in, out]
            if W.shape != layer.weight.shape:
                W = np.transpose(W, (2, 3, 1, 0))
            layer.weight = W
            if b_name in params.files:
                layer.bias = params[b_name]
            else:
                layer.bias = np.zeros_like(layer.bias)

            # Freeze layers: no weight update, pass gradients unchanged
            layer.update = lambda lr: None
            layer.backward = lambda g, alpha=None: g
            layers.append(layer)

        elif typ == 'BatchNorm2D':
            bn = BatchNormLayer(num_features=spec['num_features'])
            bn.update = lambda lr: None
            bn.backward = lambda g: g
            layers.append(bn)

        elif typ == 'ReLU':
            relu = ReLULayer()
            relu.backward = lambda g: g
            layers.append(relu)

        elif typ == 'MaxPool2D':
            pool = PoolingLayer(
                kernel_size=tuple(spec['kernel_size']),
                stride=tuple(spec['stride']),
                padding=spec['padding']
            )
            pool.backward = lambda g: g
            layers.append(pool)

        elif typ == 'GlobalAvgPool2D':
            gpool = GlobalAvgPool2D()
            gpool.backward = lambda g: g
            layers.append(gpool)

        elif typ == 'Flatten':
            flat = FlattenLayer()
            flat.backward = lambda g: g.reshape(-1, *flat._input_shape)
            layers.append(flat)

    print(f"Loaded and froze {sum(1 for l in layers if hasattr(l, 'weight'))} layers")
    return layers


def add_classifier_head(layers, feature_dim=2048, num_classes=101, dropout_prob=0.5):
    # Add new head layers on top of frozen backbone features
    # Assuming 'feature_dim' matches output feature size after backbone
    head_layers = [
        ModularLinearLayer(in_features=feature_dim, out_features=512, rng=np.random.RandomState(42)),
        BatchNormLayer(num_features=512),
        ReLULayer(),
        DropoutLayer(prob=dropout_prob),
        ModularLinearLayer(in_features=512, out_features=num_classes, rng=np.random.RandomState(42))
    ]

    # Append classifier head layers to backbone layers list
    layers.extend(head_layers)
    return layers


def load_food101_data(train_dir, val_dir, batch_size=64, num_workers=4):
    print("Loading Food-101 datasets using DataLoader...")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = ImageFolder(train_dir, transform=transform)
    val_dataset = ImageFolder(val_dir, transform=transform)

    val_dataset.class_to_idx = train_dataset.class_to_idx  # ensure consistent class indices

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader

def dataloader_to_numpy(dataloader):
    X_list, y_list = [], []
    with torch.no_grad():
        for xb, yb in tqdm(dataloader, desc="Converting DataLoader to NumPy"):
            xb = xb.cpu().permute(0, 2, 3, 1).contiguous()
            X_list.append(xb)
            y_list.append(yb.cpu())
    X = torch.cat(X_list, dim=0).numpy()
    y = torch.cat(y_list, dim=0).numpy()
    return X, y

def get_backbone_output_dim(layers, input_shape=(224, 224, 3)):
    x = np.random.randn(1, *input_shape).astype(np.float32)
    out = x
    for layer in layers:
        out = layer(out)
    # flatten output ignoring batch dimension
    return np.prod(out.shape[1:])


def create_model(arch_path="finetuned_architecture.json",
                 weights_path="finetuned_parameters.npz"):
    """
    Rebuilds and returns the model from the saved finetuned architecture
    and parameters files. This is the NumPy-only model for inference.
    """
    print(f"Loading model from {arch_path} and {weights_path} ...")
    layers = load_frozen_backbone(arch_path, weights_path)
    return CNNClassifier(layers=layers, lr=0.0, epochs=0, batch_size=1, input_shape=None)


def save_model(layers, arch_path="finetuned_architecture.json", weights_path="finetuned_parameters.npz"):
    arch = []
    params = {}
    unnamed_layer_count = 0

    for layer in layers:
        spec = {}

        if isinstance(layer, ConvLayer):
            spec['type'] = 'Conv2D'
            spec['name'] = getattr(layer, 'name', f'conv_{unnamed_layer_count}')
            spec['in_channels'] = layer.in_channels
            spec['out_channels'] = layer.out_channels
            spec['kernel_size'] = layer.weight.shape[:2]
            spec['stride'] = (1, 1)
            spec['padding'] = 'same'
            unnamed_layer_count += 1
        elif isinstance(layer, BatchNormLayer):
            spec['type'] = 'BatchNorm2D'
            spec['num_features'] = layer.num_features
            spec['name'] = getattr(layer, 'name', f'batchnorm_{unnamed_layer_count}')
            unnamed_layer_count += 1
        elif isinstance(layer, ReLULayer):
            spec['type'] = 'ReLU'
            spec['name'] = f'relu_{unnamed_layer_count}'
            unnamed_layer_count += 1
        elif isinstance(layer, PoolingLayer):
            spec['type'] = 'MaxPool2D'
            spec['kernel_size'] = layer.kernel_size
            spec['stride'] = layer.stride
            spec['padding'] = layer.padding
            spec['name'] = f'pool_{unnamed_layer_count}'
            unnamed_layer_count += 1
        elif isinstance(layer, GlobalAvgPool2D):
            spec['type'] = 'GlobalAvgPool2D'
            spec['name'] = f'gap_{unnamed_layer_count}'
            unnamed_layer_count += 1
        elif isinstance(layer, FlattenLayer):
            spec['type'] = 'Flatten'
            spec['name'] = f'flatten_{unnamed_layer_count}'
            unnamed_layer_count += 1
        else:
            continue  # Skip unknown types

        arch.append(spec)

        # Save weights
        if hasattr(layer, 'weight') or hasattr(layer, 'bias'):
            layer_name = spec['name']
            if hasattr(layer, 'weight'):
                W = layer.weight
                if W.ndim == 4:
                    W = np.transpose(W, (3, 2, 0, 1))
                params[layer_name + '.weight'] = W
            if hasattr(layer, 'bias'):
                params[layer_name + '.bias'] = layer.bias

    with open(arch_path, 'w') as f:
        json.dump(arch, f, indent=2)
    np.savez(weights_path, **params)

    print(f"Saved model architecture to {arch_path} and parameters to {weights_path}")


def finetune_food101(debug=False):
    import os

    # Paths
    train_dir = '/root/pycharm_semanticsearch/my_library/homework2/food101_split/train'
    val_dir = '/root/pycharm_semanticsearch/my_library/homework2/food101_split/validation'

    # Load original backbone architecture + weights
    base_arch_path = "base_model_architecture.json"
    base_weights_path = "base_model_parameters.npz"

    # Add trainable classifier head layers on top of frozen backbone
    layers = load_frozen_backbone(base_arch_path, base_weights_path)
    backbone_feature_dim = get_backbone_output_dim(layers)
    print(f"Backbone output feature dimension: {backbone_feature_dim}")
    backbone_feature_dim = get_backbone_output_dim(layers)
    layers = add_classifier_head(layers, feature_dim=backbone_feature_dim, num_classes=101, dropout_prob=0.5)

    # Try to load preprocessed NumPy arrays
    if all(os.path.exists(f) for f in ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy"]):
        print("Loading preprocessed NumPy arrays from disk...")
        X_train = np.load("X_train.npy")
        y_train = np.load("y_train.npy")
        X_val = np.load("X_val.npy")
        y_val = np.load("y_val.npy")
    else:
        print("Preprocessed NumPy arrays not found. Loading from DataLoader...")

        # Updated transforms with simple augmentation for training only
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        train_dataset = ImageFolder(train_dir, transform=train_transform)
        val_dataset = ImageFolder(val_dir, transform=val_transform)
        val_dataset.class_to_idx = train_dataset.class_to_idx

        # Use smaller subsets if in debug mode
        if debug:
            print("Debug Active!")
            train_dataset = torch.utils.data.Subset(train_dataset, range(0, 100))
            val_dataset = torch.utils.data.Subset(val_dataset, range(0, 20))

        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

        # Convert to NumPy
        X_train, y_train = dataloader_to_numpy(train_loader)
        X_val, y_val = dataloader_to_numpy(val_loader)

        # Save for next time
        np.save("X_train.npy", X_train)
        np.save("y_train.npy", y_train)
        np.save("X_val.npy", X_val)
        np.save("y_val.npy", y_val)

    # Train model
    cnn = CNNClassifier(
        layers=layers,
        lr=0.0003,
        epochs=2,
        batch_size=64,
        input_shape=(224, 224, 3),
        random_state=42
    )

    print("Starting fine-tuning classifier head on Food-101 dataset...")
    cnn.fit(X_train, y_train)
    print("Fine-tuning complete!")

    # Save model
    save_model(cnn.layers, arch_path="finetuned_architecture.json", weights_path="finetuned_parameters.npz")

    # Evaluate
    if hasattr(cnn, 'predict'):
        y_pred = cnn.predict(X_val)
        acc = (y_pred == y_val).mean() * 100
        print(f"Validation Accuracy after fine-tuning: {acc:.2f}%")
    else:
        print("Validation evaluation skipped (predict method not found).")

    # Summary
    print("\n=== Summary ===")
    print("- Preprocessing: Resize(224x224), Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])")
    print("- Augmentation: RandomHorizontalFlip(p=0.5)")
    print("- Optimizer: Adam, lr=0.01 on classifier head")
    print("- Epochs: 10")
    print(f"- Achieved Validation Accuracy: {acc:.2f}% (approx.)")



if __name__ == "__main__":
    finetune_food101(debug=True)
