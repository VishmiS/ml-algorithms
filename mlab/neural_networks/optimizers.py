import numpy as np
from typing import List, Dict, Any


class SGD:
    def __init__(self, lr: float = 0.01) -> None:
        self.lr = lr

    def step(self, layers: List[Any]) -> None:
        for layer in layers:
            if hasattr(layer, 'update'):
                layer.update(self.lr)


class Adam:
    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m: Dict[Any, Dict[str, np.ndarray]] = {}
        self.v: Dict[Any, Dict[str, np.ndarray]] = {}

    def step(self, layers: List[Any]) -> None:
        self.t += 1
        beta1, beta2, eps, lr = self.beta1, self.beta2, self.eps, self.lr

        for layer in layers:
            if not hasattr(layer, 'weight'):
                continue

            if layer not in self.m:
                self.m[layer] = {'weight': np.zeros_like(layer.weight)}
                self.v[layer] = {'weight': np.zeros_like(layer.weight)}
                if hasattr(layer, 'bias'):
                    self.m[layer]['bias'] = np.zeros_like(layer.bias)
                    self.v[layer]['bias'] = np.zeros_like(layer.bias)

            self.m[layer]['weight'] = beta1 * self.m[layer]['weight'] + (1 - beta1) * layer._weight_grad
            self.v[layer]['weight'] = beta2 * self.v[layer]['weight'] + (1 - beta2) * (layer._weight_grad ** 2)

            m_hat_w = self.m[layer]['weight'] / (1 - beta1 ** self.t)
            v_hat_w = self.v[layer]['weight'] / (1 - beta2 ** self.t)

            layer.weight -= lr * m_hat_w / (np.sqrt(v_hat_w) + eps)

            if hasattr(layer, 'bias') and hasattr(layer, '_bias_grad'):
                self.m[layer]['bias'] = beta1 * self.m[layer]['bias'] + (1 - beta1) * layer._bias_grad
                self.v[layer]['bias'] = beta2 * self.v[layer]['bias'] + (1 - beta2) * (layer._bias_grad ** 2)

                m_hat_b = self.m[layer]['bias'] / (1 - beta1 ** self.t)
                v_hat_b = self.v[layer]['bias'] / (1 - beta2 ** self.t)

                layer.bias -= lr * m_hat_b / (np.sqrt(v_hat_b) + eps)
