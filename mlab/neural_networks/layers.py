import numpy as np

def pad_images(X, pad_h, pad_w):
    return np.pad(X, ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='constant')


def get_patches(X, kernel_size, stride):
    kh, kw = kernel_size
    sh, sw = stride
    batch, h, w, c = X.shape
    out_h = (h - kh) // sh + 1
    out_w = (w - kw) // sw + 1

    shape = (batch, out_h, out_w, kh, kw, c)
    strides = (
        X.strides[0],
        sh * X.strides[1],
        sw * X.strides[2],
        X.strides[1],
        X.strides[2],
        X.strides[3]
    )
    patches = np.lib.stride_tricks.as_strided(X, shape=shape, strides=strides)
    return patches


class Layer:
    def forward(self, input_tensor):
        raise NotImplementedError

    def backward(self, upstream_grad):
        raise NotImplementedError


class ModularLinearLayer(Layer):
    def __init__(self, in_features, out_features, init="xavier", rng=None):
        self.in_features = in_features
        self.out_features = out_features
        self.rng = rng or np.random.default_rng()
        self._prev_input = None
        self._weight_grad = None

        if init == "he":
            std = np.sqrt(2 / in_features)
            self.weight = self.rng.normal(0, std, (in_features, out_features))
        elif init == "xavier":
            limit = np.sqrt(6 / (in_features + out_features))
            self.weight = self.rng.uniform(-limit, limit, (in_features, out_features))
        else:
            raise ValueError("Unknown initialization method")

        # REMOVE bias; BatchNorm will handle shifts
        # self.bias = np.zeros(out_features)

    def forward(self, input_tensor):
        self._prev_input = input_tensor
        return input_tensor @ self.weight  # no bias

    def __call__(self, input_tensor):
        return self.forward(input_tensor)

    def backward(self, upstream_grad, alpha=None):
        m = self._prev_input.shape[0]
        self._weight_grad = self._prev_input.T @ upstream_grad / m

        if alpha is not None:
            self._weight_grad += alpha * self.weight

        return upstream_grad @ self.weight.T

    def update(self, lr):
        self.weight -= lr * self._weight_grad


class TanhLayer(Layer):
    def __init__(self):
        self._prev_result = None

    def forward(self, input_tensor):
        self._prev_result = np.tanh(input_tensor)
        return self._prev_result

    def __call__(self, input_tensor):
        return self.forward(input_tensor)

    def backward(self, upstream_grad):
        return upstream_grad * (1 - np.square(self._prev_result))


class SigmoidLayer(Layer):
    def __init__(self):
        self._prev_result = None

    def forward(self, input_tensor):
        z = np.clip(input_tensor, -500, 500)
        self._prev_result = 1 / (1 + np.exp(-z))
        return self._prev_result

    def __call__(self, input_tensor):
        return self.forward(input_tensor)

    def backward(self, upstream_grad):
        return upstream_grad * self._prev_result * (1 - self._prev_result)


class ReLULayer(Layer):
    def __init__(self):
        self._prev_input = None

    def forward(self, input_tensor):
        self._prev_input = input_tensor
        return np.maximum(0, input_tensor)

    def __call__(self, input_tensor):
        return self.forward(input_tensor)

    def backward(self, upstream_grad):
        return upstream_grad * (self._prev_input > 0).astype(upstream_grad.dtype)


class SoftmaxLayer(Layer):
    def __init__(self):
        self._prev_result = None

    def forward(self, input_tensor):
        shifted = input_tensor - np.max(input_tensor, axis=1, keepdims=True)
        exps = np.exp(shifted)
        self._prev_result = exps / np.sum(exps, axis=1, keepdims=True)
        return self._prev_result

    def __call__(self, input_tensor):
        return self.forward(input_tensor)

    def backward(self, upstream_grad):
        s = self._prev_result
        dot = np.sum(upstream_grad * s, axis=1, keepdims=True)
        grad_input = s * (upstream_grad - dot)
        return grad_input


class BatchNormLayer(Layer):
    def __init__(self, num_features, eps=1e-5, momentum=0.9):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.training = True

        self.weight = np.ones(num_features)  # formerly gamma
        self.bias = np.zeros(num_features)   # formerly beta

        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

        self.batch_mean = None
        self.batch_var = None
        self.x_centered = None
        self.std_inv = None
        self.x_norm = None
        self._prev_input = None
        self._weight_grad = None  # formerly dgamma
        self._bias_grad = None    # formerly dbeta

    def forward(self, input_tensor):
        self._prev_input = input_tensor
        if input_tensor.ndim == 4:  # CNN case: (N, H, W, C)
            axis = (0, 1, 2)
        else:  # MLP case: (N, D)
            axis = 0

        if self.training:
            self.batch_mean = np.mean(input_tensor, axis=axis, keepdims=True)
            self.batch_var = np.var(input_tensor, axis=axis, keepdims=True)
            self.x_centered = input_tensor - self.batch_mean
            self.std_inv = 1.0 / np.sqrt(self.batch_var + self.eps)
            self.x_norm = self.x_centered * self.std_inv

            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.batch_mean.squeeze()
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * self.batch_var.squeeze()

            out = self.weight.reshape((1,) * (input_tensor.ndim - 1) + (-1,)) * self.x_norm + \
                  self.bias.reshape((1,) * (input_tensor.ndim - 1) + (-1,))
        else:
            x_norm = (input_tensor - self.running_mean.reshape((1,) * (input_tensor.ndim - 1) + (-1,))) \
                     / np.sqrt(self.running_var.reshape((1,) * (input_tensor.ndim - 1) + (-1,)) + self.eps)
            out = self.weight.reshape((1,) * (input_tensor.ndim - 1) + (-1,)) * x_norm + \
                  self.bias.reshape((1,) * (input_tensor.ndim - 1) + (-1,))

        return out

    def __call__(self, x):
        return self.forward(x)

    def backward(self, upstream_grad):
        dims = upstream_grad.ndim  # 2 for MLP, 4 for CNN

        if dims == 2:  # MLP: (N, D)
            axis = 0
            N = upstream_grad.shape[0]
        elif dims == 4:  # CNN: (N, H, W, C)
            axis = (0, 1, 2)
            N = np.prod(upstream_grad.shape[:3])
        else:
            raise ValueError(f"Unsupported input dim {dims}")

        self._bias_grad = np.sum(upstream_grad, axis=axis)
        self._weight_grad = np.sum(upstream_grad * self.x_norm, axis=axis)
        dx_norm = upstream_grad * self.weight

        dvar = np.sum(dx_norm * self.x_centered, axis=axis) * -0.5 * (self.std_inv ** 3)
        dmean = np.sum(dx_norm * -self.std_inv, axis=axis) + dvar * np.mean(-2.0 * self.x_centered, axis=axis)
        dx = (dx_norm * self.std_inv) + (dvar * 2 * self.x_centered / N) + (dmean / N)

        if dims == 4:
            dx = dx.reshape(*self._prev_input.shape)

        return dx

    def update(self, lr):
        self.weight -= lr * self._weight_grad
        self.bias -= lr * self._bias_grad

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class LeakyReLULayer(Layer):
    def __init__(self, negative_slope=0.01):
        self.negative_slope = negative_slope
        self._prev_input = None

    def forward(self, input_tensor):
        self._prev_input = input_tensor
        return np.where(input_tensor > 0, input_tensor, self.negative_slope * input_tensor)

    def __call__(self, input_tensor):
        return self.forward(input_tensor)

    def backward(self, upstream_grad):
        grad_input = np.where(self._prev_input > 0, 1, self.negative_slope)
        return upstream_grad * grad_input


class ConvLayer:
    def __init__(self, in_channels, out_channels, kernel_size, stride=(1, 1), padding='same', rng=None):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding
        self.rng = rng or np.random.default_rng()

        kh, kw = self.kernel_size
        fan_in = in_channels * kh * kw
        fan_out = out_channels * kh * kw
        std = np.sqrt(2 / (fan_in + fan_out))

        self.weight = self.rng.normal(0, std, (kh, kw, in_channels, out_channels))
        self.bias = np.zeros(out_channels)

        self._weight_grad = None
        self._bias_grad = None
        self._prev_input = None
        self._patches = None

    def __call__(self, X):
        if self.padding == 'same':
            pad_h = (self.kernel_size[0] - 1) // 2
            pad_w = (self.kernel_size[1] - 1) // 2
        else:
            pad_h, pad_w = 0, 0

        X_padded = pad_images(X, pad_h, pad_w)
        self._prev_input = X_padded

        patches = get_patches(X_padded, self.kernel_size, self.stride)
        self._patches = patches  # Cache patches for backward pass

        batch, out_h, out_w, kh, kw, c = patches.shape
        patches_reshaped = np.reshape(patches, (batch, out_h, out_w, -1))  # flatten patch dims

        W_flat = self.weight.reshape(-1, self.out_channels)

        out = patches_reshaped @ W_flat + self.bias  # shape (batch, out_h, out_w, out_channels)
        out = out.reshape(batch, out_h, out_w, self.out_channels)
        return out

    def backward(self, upstream_grad, alpha=0.0):
        patches = self._patches
        batch, out_h, out_w, kh, kw, c = patches.shape
        patches_reshaped = patches.reshape(batch, out_h, out_w, -1)

        d_out_flat = upstream_grad.reshape(batch, out_h, out_w, self.out_channels)

        # Weight gradients
        self._weight_grad = np.einsum('bijk,bijm->km', patches_reshaped, d_out_flat)
        self._weight_grad = self._weight_grad.reshape(self.weight.shape)
        if alpha != 0.0:
            self._weight_grad += alpha * self.weight

        self._bias_grad = d_out_flat.sum(axis=(0, 1, 2))

        W_flat = self.weight.reshape(-1, self.out_channels)
        d_input_flat = d_out_flat @ W_flat.T  # shape: (batch, out_h, out_w, kh*kw*c)
        d_input = d_input_flat.reshape(batch, out_h, out_w, kh, kw, c)

        grad_input = np.zeros_like(self._prev_input)
        sh, sw = self.stride

        # Base indices for top-left corners of patches
        h_idx = np.arange(out_h) * sh  # shape: (out_h,)
        w_idx = np.arange(out_w) * sw  # shape: (out_w,)

        # Meshgrid to get all patch top-left coordinates
        h_idx_grid, w_idx_grid = np.meshgrid(h_idx, w_idx, indexing='ij')  # shape: (out_h, out_w)

        # Kernel height and width indices
        kh_idx = np.arange(kh)  # (kh,)
        kw_idx = np.arange(kw)  # (kw,)

        # Broadcast kernel indices over patch positions
        h_positions = h_idx_grid[:, :, None, None] + kh_idx[None, None, :, None]  # (out_h, out_w, kh, 1)
        w_positions = w_idx_grid[:, :, None, None] + kw_idx[None, None, None, :]  # (out_h, out_w, 1, kw)

        # Broadcast to batch dimension: (batch, out_h, out_w, kh, kw)
        h_positions = np.broadcast_to(h_positions, (batch, out_h, out_w, kh, kw))
        w_positions = np.broadcast_to(w_positions, (batch, out_h, out_w, kh, kw))

        # Repeat for channels dimension: (batch, out_h, out_w, kh, kw*c)
        h_positions = np.repeat(h_positions, c, axis=-1)
        w_positions = np.repeat(w_positions, c, axis=-1)

        # Flatten arrays for advanced indexing
        flat_h = h_positions.flatten()
        flat_w = w_positions.flatten()
        flat_c = np.tile(np.arange(c), batch * out_h * out_w * kh * kw)
        flat_batch = np.repeat(np.arange(batch), out_h * out_w * kh * kw * c)
        flat_vals = d_input.flatten()

        # Add gradients into the correct positions of grad_input
        np.add.at(grad_input, (flat_batch, flat_h, flat_w, flat_c), flat_vals)

        if self.padding == 'same':
            return grad_input
        else:
            pad_h = (kh - 1) // 2
            pad_w = (kw - 1) // 2
            h_trim = grad_input.shape[1] - 2 * pad_h
            w_trim = grad_input.shape[2] - 2 * pad_w
            return grad_input[:, :h_trim, :w_trim, :]

    def update(self, lr):
        self.weight -= lr * self._weight_grad
        self.bias -= lr * self._bias_grad

    def get_output_shape(self, input_shape):
        h, w, _ = input_shape
        sh, sw = self.stride
        if self.padding == 'same':
            out_h = int(np.ceil(h / sh))
            out_w = int(np.ceil(w / sw))
        else:
            kh, kw = self.kernel_size
            out_h = (h - kh) // sh + 1
            out_w = (w - kw) // sw + 1
        return (out_h, out_w, self.out_channels)


class PoolingLayer:
    def __init__(self, kernel_size, stride=(2, 2), padding=0):
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        if isinstance(padding, list):
            self.padding = tuple(padding)
        else:
            self.padding = padding

    def __call__(self, X):
        self._previous_input = X
        self._input_shape = X.shape

        # Padding calculation
        pad_h = (self.kernel_size[0] - 1) // 2
        pad_w = (self.kernel_size[1] - 1) // 2

        # Pad input
        if isinstance(self.padding, (tuple, list)):
            pad_h, pad_w = self.padding
            if pad_h > 0 or pad_w > 0:
                X_padded = np.pad(X, ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='constant')
            else:
                X_padded = X
        else:
            if self.padding > 0:
                X_padded = np.pad(X, ((0, 0), (self.padding, self.padding), (self.padding, self.padding), (0, 0)),
                                  mode='constant')
            else:
                X_padded = X

        patches = get_patches(X_padded, self.kernel_size, self.stride)
        self._patches = patches

        out = patches.max(axis=(3, 4))
        return out



    def backward(self, upstream_grad, alpha=0.0):
        X = self._previous_input
        batch, h, w, c = X.shape
        kh, kw = self.kernel_size
        stride_h, stride_w = self.stride

        patches = self._patches  # shape (batch, out_h, out_w, kh, kw, c)
        batch, out_h, out_w, kh, kw, c = patches.shape

        grad_input = np.zeros_like(X)

        # For each position, find max indices over kernel height and width
        max_mask = (patches == patches.max(axis=(3, 4), keepdims=True))  # bool mask shape same as patches

        # For each output position, distribute upstream grad only to max locations
        for i in range(out_h):
            for j in range(out_w):
                h_start = i * stride_h
                w_start = j * stride_w

                # gradient for this patch and batch and channels
                grad_patch = upstream_grad[:, i, j, :]  # shape (batch, c)

                # expand grad_patch to shape (batch, kh, kw, c)
                grad_patch_expanded = grad_patch[:, None, None, :]

                # mask this gradient with max_mask for corresponding patch
                grad_to_add = grad_patch_expanded * max_mask[:, i, j, :, :, :]

                # sum over kh and kw should be 1 (only one max per patch)
                # add to grad_input slice
                grad_input[:, h_start:h_start + kh, w_start:w_start + kw, :] += grad_to_add

        return grad_input

    def get_output_shape(self, input_shape):
        h, w, c = input_shape
        out_h = (h - self.kernel_size[0]) // self.stride[0] + 1
        out_w = (w - self.kernel_size[1]) // self.stride[1] + 1
        return (out_h, out_w, c)


class FlattenLayer:
    def __init__(self):
        self._input_shape = None  # Store input shape to reshape gradients correctly

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        # Store original input shape
        self._input_shape = X.shape
        # Flatten all dimensions except batch
        return X.reshape(X.shape[0], -1)

    def backward(self, grad_output):
        # Reshape gradient to original input shape
        return grad_output.reshape(self._input_shape)

    def update(self, lr):
        # No parameters, so no update needed
        pass


class GlobalAvgPool2D:
    def __init__(self):
        self._input_shape = None

    def forward(self, X):
        """
        Input shape: (batch_size, height, width, channels) or (batch_size, channels, height, width)
        We'll assume NHWC format: (N, H, W, C)
        """
        self._input_shape = X.shape
        # Average across spatial dimensions H and W, keep dims for broadcasting in backward
        return X.mean(axis=(1, 2))

    def backward(self, grad_output):
        """
        Distribute gradients equally to each spatial position.
        grad_output shape: (batch_size, channels)
        """
        batch_size, H, W, C = self._input_shape
        # Expand grad_output to match input shape divided by spatial size
        grad_input = np.repeat(grad_output[:, None, None, :], H, axis=1)
        grad_input = np.repeat(grad_input, W, axis=2)
        grad_input /= (H * W)
        return grad_input

    def update(self, lr):
        # No parameters, no update
        pass

    def __call__(self, X):
        return self.forward(X)

class DropoutLayer:
    def __init__(self, prob=0.5, random_state=None):
        """
        Dropout layer.
        Args:
            prob (float): probability of dropping a neuron output (between 0 and 1).
            random_state (np.random.RandomState or int or None): for reproducibility.
        """
        self.prob = prob
        if random_state is None:
            self.rng = np.random.RandomState()
        elif isinstance(random_state, int):
            self.rng = np.random.RandomState(random_state)
        else:
            self.rng = random_state
        self.mask = None
        self.training = True  # Set to False during evaluation/inference

    def forward(self, X):
        if self.training:
            self.mask = (self.rng.rand(*X.shape) >= self.prob) / (1.0 - self.prob)
            return X * self.mask
        else:
            # During inference, do nothing (scale handled in training)
            return X

    def backward(self, grad):
        # Gradient only flows through neurons that were not dropped
        return grad * self.mask

    def update(self, lr):
        # No parameters to update
        pass

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def __call__(self, x):
        return self.forward(x)