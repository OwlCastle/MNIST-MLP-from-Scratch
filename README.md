# MNIST MLP from Scratch

## Overview

This project implements a multilayer perceptron (MLP) from scratch using NumPy for handwritten digit recognition on the MNIST dataset.

Fully connected layers, activation functions, loss functions, backpropagation, and optimization are implemented without relying on deep learning frameworks or automatic differentiation.

The project also investigates how activation functions, loss functions, weight decay, network depth, and model capacity affect convergence and classification performance.

## Dataset

The MNIST dataset contains 70,000 grayscale images of handwritten digits from 0 to 9.

- Training samples: 60,000
- Test samples: 10,000
- Image dimensions: 28 × 28
- Input dimensions: 784
- Number of classes: 10

Images are flattened into feature vectors and normalized to the range [0, 1]. Class labels are converted into one-hot vectors during training.

Dataset sources:

- [MNIST Dataset](https://yann.lecun.com/exdb/mnist/)
- [MNIST on Hugging Face](https://huggingface.co/datasets/ylecun/mnist)
- [MNIST Raw Data Files](https://storage.googleapis.com/cvdf-datasets/mnist/)

## Implementation

The neural network is built using modular components implemented with NumPy:

- Sequential network architecture
- Fully connected layers
- Sigmoid and ReLU activation functions
- Euclidean loss
- Softmax cross-entropy loss
- Manual forward and backward propagation
- Mini-batch stochastic gradient descent
- L2 weight decay
- Numerical gradient checking
- Training and test loss and accuracy visualization

Numerically stable implementations of sigmoid and softmax are used to reduce the risk of exponential overflow.

## Gradient Verification

Analytical gradients are verified using the central finite difference method on a small neural network before the comparative experiments.

| Activation | Loss Function | Maximum Relative Error |
|---|---|---:|
| Sigmoid | Euclidean | 9.352e-10 |
| Sigmoid | Softmax Cross-Entropy | 2.393e-9 |
| ReLU | Euclidean | 3.363e-10 |
| ReLU | Softmax Cross-Entropy | 8.973e-10 |

All maximum relative errors are below 3e-9, demonstrating agreement between analytical and numerical gradients in the tested configurations.

## Experimental Setup

The main comparative experiments use the following settings:

| Parameter | Value |
|---|---|
| Optimizer | SGD |
| Learning rate | 0.1 |
| Batch size | 100 |
| Epochs | 20 |
| Random seed | 2024 |
| Training samples | 60,000 |

A supplementary experiment uses a stratified subset of 5,000 training samples and 60 epochs to investigate regularization under stronger overfitting.

Experimental configurations and training budgets are fixed before evaluation. Reported results correspond to the final epoch rather than the best-performing test epoch.

## Experimental Results

### Activation and Loss Functions

| Activation | Euclidean Loss | Softmax Cross-Entropy |
|---|---:|---:|
| Sigmoid | 93.80% | 95.20% |
| ReLU | 94.05% | 97.83% |

ReLU with its corresponding initialization achieves faster convergence than sigmoid. Softmax cross-entropy also produces higher classification accuracy than Euclidean loss in the tested configurations.

### Effect of Weight Decay

| Weight Decay | Full Dataset | Reduced Dataset |
|---|---:|---:|
| 0 | 97.83% | 94.40% |
| 0.001 | 97.47% | 94.52% |
| 0.01 | 94.12% | 94.16% |

With the full training dataset, weight decay does not improve final test accuracy.

In the reduced-data experiment, a weight decay of 0.001 decreases the final test loss from 0.2290 to 0.1937, a reduction of approximately 15.4%.

Excessive regularization limits the fitting capacity of the network.

### Network Depth and Capacity

| Network Architecture | Parameters | Test Accuracy |
|---|---:|---:|
| 784-128-10 | 101,770 | 97.83% |
| 784-112-112-10 | 101,706 | 97.81% |
| 784-256-128-10 | 235,146 | 98.14% |

The two-hidden-layer network with approximately the same parameter count converges faster during early training but achieves nearly identical final accuracy.

Increasing both network depth and width results in the highest observed test accuracy of 98.14%.

## Key Findings

- Manual backpropagation agrees closely with numerical gradient estimates.
- ReLU provides faster convergence than sigmoid under the tested initialization settings.
- Softmax cross-entropy is more effective than Euclidean loss for this classification task.
- The benefits of weight decay depend on the degree of overfitting.
- Increasing network depth alone does not necessarily improve final classification accuracy.
- Increasing model capacity can improve performance, although it may also increase overfitting.

## Repository Structure

```text
MNIST-MLP-from-Scratch/
├── mlp.ipynb
├── mlp_experiments.ipynb
├── data/
│   ├── train-images-idx3-ubyte.gz
│   ├── train-labels-idx1-ubyte.gz
│   ├── t10k-images-idx3-ubyte.gz
│   └── t10k-labels-idx1-ubyte.gz
└── README.md
```

- `mlp.ipynb`: Core neural network implementation and baseline experiments.
- `mlp_experiments.ipynb`: Extended comparative experiments, numerical gradient verification, and performance analysis.
- `data/`: Local dataset directory to be created before execution. Dataset files are not included in the repository.

## Requirements

- Python 3
- NumPy
- Matplotlib
- tqdm
- requests
- Jupyter Notebook

Install the dependencies:

```bash
pip install numpy matplotlib tqdm requests notebook
```

## Usage

1. Download the four original MNIST gzip files.
2. Create a `data` directory alongside the notebooks.
3. Place the downloaded `.gz` files inside the directory without extracting them.
4. Open either notebook and execute all cells.

Both notebooks include training procedures, evaluation metrics, and visualizations.

The extended experiments use a fixed random seed for reproducibility. The baseline notebook does not use a fixed seed, so its results may vary slightly between runs.

## Technologies

Python · NumPy · Matplotlib · Jupyter Notebook · Deep Learning · Neural Networks · Computer Vision

## Acknowledgments

This project was developed as part of a deep learning course using the provided notebook framework.

The MNIST dataset was introduced by Yann LeCun, Corinna Cortes, and Christopher J. C. Burges.
