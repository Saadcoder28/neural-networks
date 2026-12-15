# Neural Network from Scratch

A two-layer neural network written in NumPy that classifies IMDb movie reviews as positive or negative. The forward pass, backpropagation and SGD updates are written by hand, with no deep learning framework.

## Results

| Version | Test accuracy |
| --- | --- |
| Original settings (8 epochs, learning rate 0.005) | 78.00% |
| Current settings (20 epochs, learning rate 0.05, best validation epoch) | 86.78% |

Measured on the standard 25,000-review IMDb test set. The learning rate was chosen on a 10% validation split, not on the test set.

## How it works

1. Reviews are lowercased and split into word tokens.
2. The 10,000 most common tokens become a bag-of-words count vector.
3. A 128-unit ReLU hidden layer feeds a 2-class softmax output.
4. Training uses mini-batch SGD on cross-entropy loss, then restores the weights from the best validation epoch.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python neural_network.py
```

The first run downloads the IMDb dataset (about 80 MB). The full word-count matrices are held in memory, so allow a few GB of RAM.

## Tests

```bash
python -m pytest
```

The tests compare the hand-written gradients with numerical gradients for every weight and bias.

## Limitations

- Bag-of-words ignores word order, so phrases like "not good" are hard to classify.
- Validation accuracy varies by several points between epochs, which is why the best epoch is kept.

## Dataset

[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011)
