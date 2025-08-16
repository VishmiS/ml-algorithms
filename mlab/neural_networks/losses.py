import numpy as np


def mse_loss(pred, target):
    return np.mean((pred - target) ** 2)


def mse_loss_derivative(pred, target):
    return 2 * (pred - target) / np.prod(target.shape)


def cross_entropy_loss(pred, target, one_hot=True):
    epsilon = 1e-12
    pred = np.clip(pred, epsilon, 1. - epsilon)
    if one_hot:
        return -np.mean(np.sum(target * np.log(pred), axis=1))
    else:
        return -np.mean(np.log(pred[np.arange(len(target)), target]))


def cross_entropy_derivative(pred, target):
    epsilon = 1e-12
    pred = np.clip(pred, epsilon, 1. - epsilon)
    return -(target / pred) / pred.shape[0]
