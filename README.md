# Generative Adversarial Neural Network

A learning project that trains a GAN to generate Fashion-MNIST images (28x28 grayscale clothing images) with TensorFlow/Keras.

## What it does

- Loads Fashion-MNIST from local IDX files and builds a `tf.data` pipeline (cache, shuffle, batch 128, prefetch)
- Trains a generator and a discriminator against each other with a custom subclassed training loop
- Generates new Fashion-MNIST-style images from random noise and visualizes them

## Dataset

Fashion-MNIST, 60,000 training images of 28x28 grayscale clothing items, stored as IDX files in `data/` (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, plus the `t10k` test files). Images are scaled to [0, 1] and given a channel dimension.

## Model

- **Generator:** Dense layer reshaped to 7x7x128, then upsampling + convolutional blocks up to 28x28x1. Takes a 128-dimensional noise vector.
- **Discriminator:** convolutional blocks (32 filters, 5x5 kernels) with LeakyReLU and dropout, ending in a single sigmoid output.
- **Training loop:** a subclassed `FashionGans` model with a custom `train_step` — the discriminator is trained on real and generated images (with label noise on the real labels), then the generator is trained to fool it. Binary cross-entropy losses, Adam optimizers.

The trained networks are saved as `generator.h5` and `discriminator.h5`.

## Results

No quantitative metric (such as FID) is reported. Training progress is tracked through the logged discriminator and generator losses per epoch (final epochs log dLoss around 0.29-0.44 and gLoss around 0.06-0.57), and by visually inspecting the generated images.

## Project structure

```
Generative adversarial neural network.ipynb   # dataset pipeline, model build, training loop
generator.h5                                  # trained generator
discriminator.h5                              # trained discriminator
data/                                         # Fashion-MNIST IDX files
```

## How to run

1. Install the dependencies: TensorFlow/Keras, NumPy, Matplotlib.
2. Open `Generative adversarial neural network.ipynb` in Jupyter and run the cells in order.
3. To generate images without retraining, load `generator.h5` and feed it random noise of shape (n, 128, 1), as in the "Test out the generator" section.
