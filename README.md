# Vehicle Damage Classifier

A convolutional neural network that classifies vehicle damage from photos into 6 categories. Built to explore whether a lightweight CNN trained from scratch can match a heavyweight pretrained model (ResNet50) on a relatively small, imbalanced image dataset.

## The Problem

Insurance companies and fleet operators spend time manually inspecting damage photos to categorise claims. An accurate image classifier cuts that triage time and routes claims to the right team faster. The practical challenge here is that some damage types (crack: 171 images) are far rarer than others (scratch: 2,349 images), which pushes naive models toward the majority classes.

## What I Did

* Organised 7,200 labelled vehicle damage images into class directories for training
* Trained a custom 3 layer CNN (Conv2D, MaxPooling, Dense) from scratch as the baseline
* Trained a second CNN with class weighting to compensate for the 13.7x imbalance between scratch and crack
* Fine tuned ResNet50 (ImageNet pretrained) via transfer learning on the same dataset
* Compared all three models on validation accuracy and per class F1

## Dataset

7,200 images across 6 damage categories:

| Category | Images | Share |
|---|---|---|
| Scratch | 2,349 | 32.7% |
| Dent | 2,079 | 28.9% |
| Glass Shatter | 1,185 | 16.5% |
| Lamp Broken | 882 | 12.3% |
| Tire Flat | 534 | 7.4% |
| Crack | 171 | 2.4% |

Split: 5,763 training and 1,437 validation (80 to 20). Class imbalance ratio: 13.7x. Dataset not included due to size.

## Results

| Model | Validation Accuracy |
|---|---|
| CNN (baseline, no class weighting) | **82.7%** |
| CNN with class weighting | 58.6% |
| ResNet50 (transfer learning) | 42.7% |

The baseline CNN is the winner on raw accuracy. However, raw accuracy is misleading here given the class imbalance. The transfer learning model tells a more honest story per class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Crack | 0.08 | 0.50 | 0.14 |
| Dent | 0.44 | 0.14 | 0.22 |
| Glass Shatter | 0.50 | 0.71 | 0.59 |
| Lamp Broken | 0.34 | 0.53 | 0.41 |
| Scratch | 0.56 | 0.42 | 0.48 |
| Tire Flat | 0.55 | 0.64 | 0.59 |

The baseline CNN's 82.7% accuracy is inflated by its tendency to predict scratch and dent. The transfer learning model at 42.7% accuracy is worse overall but more balanced across rare classes. This is a known trade off when class imbalance is severe and training data is limited.

## Visualisations

![CNN training accuracy](figures/cnn_training_accuracy.png)

![CNN training loss](figures/cnn_training_loss.png)

![Confusion matrix](figures/confusion_matrix.png)

![Transfer learning history](figures/transfer_learning_history.png)

## How to Run

1. Place the `train/` folder (images and labels CSV) in the same directory as the notebook
2. Install dependencies: `pip install -r requirements.txt`
3. Run all cells top to bottom in Jupyter
4. Figures save automatically to the `figures/` folder

## Tools

Python | TensorFlow Keras | scikit-learn | pandas | NumPy | Pillow | matplotlib | Jupyter
