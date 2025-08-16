# Task 2: Fine-Tune CNN on Food-101 Dataset  
**Task UUID:** c9f5d0e2-6d4a-4c8f-9f3a-8d5f7e9f4c0b

---

## Objective  
The objective of this task is to fine-tune a pre-trained Convolutional Neural Network (CNN) to perform accurate image classification on the Food-101 dataset. By leveraging transfer learning, the goal is to achieve high classification accuracy while reducing training time and computational costs compared to training a model from scratch.

---

## Dataset: Food-101  
- **Description:** Contains 101 food categories with a total of 101,000 images. Each category has 750 training images and 250 test images.  
- **Source:** Available from official Food-101 dataset repositories.  
- **Input:** Images of various foods in jpg/png format.  
- **Labels:** 101 distinct food classes.

---

## Steps  

### 1. Data Preparation  
- Download the Food-101 dataset and organize images into `train/` and `test/` folders by category.  
- Preprocess images as follows:  
  - Resize all images to 224x224 pixels to match typical input size of CNNs.  
  - Normalize pixel values using mean = [0.485, 0.456, 0.406] and std = [0.229, 0.224, 0.225].  
  - Apply data augmentation to training images such as random horizontal flips, rotations, and color jitter to improve generalization.  
- Use PyTorch’s `torchvision.datasets.ImageFolder` to load datasets and create `DataLoader` objects with suitable batch size (e.g., 32 or 64), enabling shuffling for training.

---

### 2. Model Selection
The model used for fine-tuning is a **custom convolutional neural network (CNN) backbone** that has been pre-trained on ImageNet-like data. Instead of using standard pre-built architectures such as ResNet or VGG, the backbone architecture is defined explicitly and saved in a JSON format, which describes the sequence and parameters of layers (e.g., convolutional layers, batch normalization, activation functions).

This custom CNN is implemented from scratch using **NumPy-based building blocks**, where core layers such as `Conv2D` (convolutional layers), `BatchNorm` (batch normalization), `ReLU` (activation), `Pooling`, and other operations are manually coded to perform forward and backward passes without relying on deep learning frameworks like PyTorch or TensorFlow. This approach allows full control over the computations and weight management.

To adapt this backbone for the Food-101 classification task, a **new classifier head is appended on top** of the frozen backbone features. This classifier head is composed of:

- A **fully connected linear layer** that reduces the high-dimensional feature vector output from the backbone to an intermediate size (e.g., 512 units).
- A **batch normalization layer** that normalizes these intermediate features to improve training stability and speed.
- A **ReLU activation layer** to introduce non-linearity.
- A **dropout layer** with a dropout probability (e.g., 0.5) to reduce overfitting by randomly disabling a subset of neurons during training.
- A final **fully connected linear layer** that maps the intermediate representation to the output space of 101 classes, corresponding to the Food-101 categories.

This head is trainable, while the backbone layers remain **frozen** during fine-tuning — meaning their weights are not updated. This strategy leverages the general visual features already learned by the backbone, focusing training on learning the dataset-specific decision boundaries in the classifier head. This reduces training time and helps prevent overfitting when the available training data is limited.

---

### 3. Transfer Learning Strategy  
- Freeze the early layers of the model (e.g., the first 3-4 residual blocks) to retain general feature extractors learned from ImageNet.  
- Unfreeze later layers to allow learning of dataset-specific features.  
- Replace the final fully connected layer (`fc`) to output 101 classes instead of the original 1000:
- `model.fc = nn.Linear(model.fc.in_features, 101)`

---

### 4. Training
- Optimizer: Fixed learning rate (0.0003) with no LR scheduling.
- Loss: Cross-entropy within the custom CNNClassifier.
- Epochs: 2 (in debug mode); typically 10-20 for final run.
- No weight decay used.
- Metrics tracked: Validation accuracy only.

### 5. Evaluation
- After each epoch, the model is evaluate on the test dataset.

- Evaluation focuses solely on top-1 accuracy on validation split.

### 6. Results
- Expected accuracy depends heavily on number of epochs and data size. Debug mode uses small datasets, so accuracy is only indicative.
- Augmentation used: RandomHorizontalFlip(p=0.5) only.

