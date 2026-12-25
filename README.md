
# Neural Network 🧠

A hands-on implementation of a neural network built to explore core deep learning concepts—from forward propagation, embeddings, and Softmax activations to Cross-Entropy loss, backpropagation, and gradient descent. Inspired by the foundational 2003 paper *A Neural Probabilistic Language Model* by Bengio et al.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Overview

This repository documents the process of building, training, and evaluating a neural network. It serves as both a learning resource and a clean baseline for experimenting with architectures, loss functions, and optimization techniques.

## ✨ Features

- **Core Architecture:** Customizable layers, weights, and biases
- **Forward Propagation:** Matrix-based computations through hidden and output layers
- **Activation Functions:** Softmax output layer for probability distributions (plus hidden activations like tanh/ReLU)
- **Loss Function:** Cross-Entropy / Negative Log-Likelihood loss
- **Backpropagation:** Gradient calculation and weight updates via gradient descent
- **Training & Evaluation:** Loss tracking and epoch logging

## 🧮 Theory: Softmax & Cross-Entropy Loss

### Softmax
The final layer of the network outputs raw, unscaled scores called **logits** ($z_i$). **Softmax** converts these logits into a valid probability distribution where every value is between `0` and `1` and all values sum to `1.0`:

$$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{N} e^{z_j}}$$

- **Exponentiation ($e^{z_i}$):** Ensures positive values and amplifies higher scores.
- **Normalization ($\div \sum e^{z_j}$):** Scales the outputs into probabilities.

### Cross-Entropy Loss (Negative Log-Likelihood)
To measure how far the predicted probability distribution is from the true target class, the model uses **Cross-Entropy Loss**:

$$L = -\ln(p_{\text{true}})$$

where $p_{\text{true}}$ is the probability assigned to the correct class. High confidence in the right answer produces a loss close to `0`, while low confidence incurs a heavy penalty.

## 📊 Results

| Metric | Value |
| :--- | :--- |
| **Final Loss** | **2.431** |
| **Avg. Probability on True Class** | $e^{-2.431} \approx \mathbf{0.088}$ (~8.8%) |

### Interpreting the 2.431 Loss
To evaluate a loss of `2.431`, compare it against the random-guessing baseline $\ln(N)$, where $N$ is the number of classes:

- **27 classes** (e.g., characters `a–z` + special token): Random guessing is $\ln(27) \approx 3.296$. A loss of **2.431** shows the model has learned meaningful patterns and significantly beats random guessing.
- **10 classes:** Random guessing is $\ln(10) \approx 2.303$, indicating the model still needs tuning (e.g., learning rate, more epochs, or initialization adjustments).

## 📚 Research Paper Reference

This implementation draws from the landmark neural language modeling paper:

> **Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003).**  
> *"A Neural Probabilistic Language Model."*  
> *Journal of Machine Learning Research (JMLR), 3, 1137–1155.*

**Key contributions applied here:**
- Learning dense **embeddings** (distributed representations) alongside the network weights.
- Using a **Softmax** output layer paired with **Negative Log-Likelihood (Cross-Entropy)** loss to predict the next token in a sequence.

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** NumPy / PyTorch *(keep the ones you use)*