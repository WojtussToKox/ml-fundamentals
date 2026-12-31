# Digit Recognizer v1

A small supervised machine learning project for recognizing handwritten digits using the K-Nearest Neighbors (KNN) algorithm and scikit-learn.

The main objective is to understand the complete workflow of a classification experiment: exploring data, splitting a dataset, training a classifier, evaluating predictions, and analyzing errors.

## Dataset

The project uses the built-in `load_digits` dataset from scikit-learn. No external dataset download is required.

| Property | Value |
| --- | --- |
| Number of samples | 1,797 |
| Image resolution | 8 × 8 pixels |
| Features per sample | 64 |
| Pixel intensity range | 0–16 |
| Classes | 10 (digits 0–9) |

Images are represented as 64-element feature vectors for model training and reshaped into 8 × 8 arrays for visualization. Dataset exploration includes checking array shapes, data types, pixel values, and class distributions.

## Data splitting

The dataset was split using `train_test_split` in two stages:

| Split | Samples | Approximate proportion |
| --- | ---: | ---: |
| Training | 1,257 | 70% |
| Validation | 270 | 15% |
| Test | 270 | 15% |

Both splits use stratification to preserve class proportions and `random_state=42` for reproducibility.

The training set is used to fit the classifier, and the validation set is used to evaluate its predictions. The test set is held out for a later model comparison and has not been used for model selection or performance evaluation.

## Model

The classifier is scikit-learn's `KNeighborsClassifier` with `n_neighbors=3`. It classifies an unseen image by finding the three nearest training examples in the 64-dimensional pixel feature space and voting on their labels. The default distance metric is equivalent to Euclidean distance, and neighbors have equal voting weights.

The value of `k` was fixed for this initial experiment rather than selected through hyperparameter tuning.

## Results

The following results were obtained on the **validation set**:

| Metric | Value |
| --- | ---: |
| Accuracy | 97.78% |
| Correct predictions | 264 / 270 |
| Incorrect predictions | 6 / 270 |
| Error rate | 2.22% |

Accuracy was calculated manually by comparing predicted and true labels and verified using scikit-learn's `accuracy_score`. A confusion matrix was also generated to examine class-specific errors.

These results are not final test-set results.

## Error analysis

All six misclassified validation images were visualized and inspected.

| True label | Predicted label | Count | Possible explanation |
| ---: | ---: | ---: | --- |
| 5 | 9 | 1 | The top stroke blends into a loop-like shape. |
| 9 | 8 | 1 | The lower stroke resembles a partial second loop. |
| 9 | 4 | 1 | The shape resembles a Y or an unusually written 4. |
| 8 | 6 | 1 | The upper loop has no clearly visible opening. |
| 8 | 1 | 2 | Narrow, poorly defined loops create a predominantly vertical shape. |

Digit 8 was the most difficult class in this experiment: 23 out of 26 validation examples were classified correctly.

These visual observations suggest possible explanations, not verified causes. KNN compares pixel intensities rather than explicitly detecting loops, strokes, or other geometric features.

## Limitations

- The low image resolution may obscure important details, although its effect was not tested independently.
- Pixel-based distances are sensitive to shifts and variations in handwriting.
- The model was evaluated on a single validation split with a fixed value of `k`.
- Performance on external images or the held-out test set has not yet been established.

## How to run

Requirements: Python 3, NumPy, Matplotlib, scikit-learn, and JupyterLab.

From the project directory on Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib scikit-learn jupyterlab
jupyter lab
```

Open the Digit Recognizer v1 notebook (`01_digits_v1.ipynb` in the project, or its uploaded copy), select the Python environment, and run all cells from top to bottom.

## Next steps

- Implement KNN from scratch using NumPy.
- Compare different values of `k` using the validation set.
- Compare the custom implementation with scikit-learn.
- Evaluate the final selected model on the held-out test set during the later model comparison stage.
