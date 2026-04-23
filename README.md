# ML2 — Neural Network From Scratch and a CNN for Big Cats

## About the course

This repository is part of my coursework for **Deep Learning (ML2)**, a university course covering modern deep learning. Topics include neural-network training and optimization, convolutional architectures, sequence models (RNN/LSTM/Transformers), generative models (VAEs/GANs/diffusion), adversarial robustness, and self-supervised/contrastive learning.

## About this assignment

HW1 has two programming halves. The first is a **neural network implemented from scratch** — forward and backward passes written out by hand, weights and biases `W1, W2, b1, b2` stored explicitly, and the full training loop built without `autograd`. The second half trains a **CNN on a "big cats" image dataset** (`BigCatDataset`), using PyTorch's `Dataset` / `DataLoader`, proper data augmentation, and the standard training / validation split. Both trained models are saved as pickle files.

## Contents

- `HW1.ipynb` — main notebook containing both halves of the assignment
- `HW1.pdf` — exported PDF of the notebook
- `Q4Part1.py` — standalone CNN training script for the big-cats dataset
- `HW1.pkl` — saved weights for the from-scratch network (`W1`, `W2`, `b1`, `b2`)
- `CatCNN.pkl` — saved weights for the CNN classifier

---

Suheil Khourieh
