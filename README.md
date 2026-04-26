# Advanced Deep Learning Exercises

This repository contains advanced deep learning exercises implemented in Python and PyTorch. The project focuses on modern computer vision and generative modelling techniques, including Vision Transformers (ViT), CrossViT, diffusion models, and energy-based models (EBMs). Each exercise combines theoretical understanding with practical implementation and experimentation.

## Overview

The repository is divided into three main exercises:

- Exercise 1: Vision Transformers, CrossViT, and ResNet18 for image classification  
- Exercise 2: Diffusion models for generative image modelling  
- Exercise 3: Energy-based models for sampling and out-of-distribution analysis  

These exercises demonstrate both discriminative and generative deep learning workflows.

## Exercise 1: Vision Transformer, CrossViT, and ResNet18

This exercise focuses on image classification using transformer-based and convolutional architectures.

Vision Transformer (ViT) processes images by splitting them into patches and applying self-attention. CrossViT extends this approach by introducing multi-scale patches and cross-attention between branches. ResNet18 is used as a convolutional baseline for comparison.

Key tasks:

- Implement Vision Transformer (ViT)  
- Implement CrossViT with multi-scale attention  
- Use ResNet18 as a CNN baseline  
- Train and evaluate models on image data  
- Compare transformer-based models with CNNs  

## Exercise 2: Diffusion Models

This exercise focuses on diffusion-based generative models.

Diffusion models learn to generate images by reversing a gradual noise-adding process. A neural network is trained to predict and remove noise at each timestep.

Key tasks:

- Implement forward diffusion (noise addition)  
- Implement reverse denoising process  
- Train a model to predict noise  
- Experiment with different beta schedules  
- Generate images from random noise  

## Exercise 3: Energy-Based Models

This exercise focuses on energy-based models for learning data distributions.

The model assigns low energy to real samples and higher energy to unrealistic ones. Training involves sampling methods such as MCMC and SGLD.

Key tasks:

- Implement an Energy-Based Model (EBM)  
- Train using sampling-based methods  
- Apply MCMC and SGLD sampling  
- Generate negative samples  
- Perform out-of-distribution (OOD) analysis  

## Technologies Used

- Python  
- PyTorch  
- Torchvision  
- NumPy  
- Matplotlib  
- Jupyter Notebook  

## Repository Structure

Advanced-deep-learning-exercises/  
│  
├── Exercise 1/  
├── Exercise 2/  
├── Exercise 3/  
└── README.md  

## How to Run

Clone the repository:

git clone https://github.com/Simu-Sultana/Advanced-deep-learning-exercises.git  
cd Advanced-deep-learning-exercises  

Create a virtual environment:

python -m venv venv  

Activate the environment:

Windows:  
venv\Scripts\activate  

macOS/Linux:  
source venv/bin/activate  

Install dependencies:

pip install torch torchvision numpy matplotlib jupyter  

Run Jupyter Notebook:

jupyter notebook  

## Results and Learning Outcomes

This project demonstrates practical implementation of modern deep learning techniques. Transformer-based models (ViT and CrossViT) are applied to image classification and compared with CNNs. Diffusion models are used for image generation through iterative denoising. Energy-based models demonstrate sampling-based learning and out-of-distribution detection.

## Conclusion

The repository provides hands-on experience with advanced deep learning architectures and training methods, covering transformers, generative models, and energy-based approaches.

## Author

Simu Sultana  
