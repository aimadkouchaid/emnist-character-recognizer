# EMNIST Character Recognizer

Handwritten character recognition for digits and letters (0-9, A-Z, a-z). The neural network is written from scratch in NumPy, without a machine learning framework, and a small Flask web app lets you upload an image and see the prediction.

**Test accuracy: 84.56%** on EMNIST ByClass, across 62 classes.

<p>
  <img src="screenshots/screenshot1.png" width="48%" alt="The web app predicting an uploaded letter B">
  <img src="screenshots/screenshot2.png" width="48%" alt="Second example prediction in the web app">
</p>
<p>
  <img src="screenshots/screenshot3.png" width="48%" alt="Third example prediction in the web app">
  <img src="screenshots/screenshot4.png" width="48%" alt="Fourth example prediction in the web app">
</p>

## How it works

1. **Prepare the image.** The app converts the upload to grayscale, makes the background dark if needed, removes faint noise, crops to the character, and centers it on a 28 × 28 grid like the EMNIST images.
2. **Predict.** The 784 pixels go through the network, which returns a probability for each of the 62 classes.
3. **Show the result.** The page shows the predicted character, the confidence, and the 28 × 28 image the network saw.

## Model

| Part | Details |
|---|---|
| Layers | 784 → 512 → 256 → 62, fully connected |
| Activations | ReLU in the hidden layers, softmax at the output |
| Loss | Cross-entropy |
| Training | Mini-batch gradient descent, 15 epochs, batch size 64, learning rate 0.1 |
| Data | EMNIST ByClass |

The forward pass, backpropagation and weight updates are all in [`model_training/model.py`](model_training/model.py). TensorFlow Datasets is used only to download the data for training.

## Run

You need Python 3. The trained weights are included, so there is no training step.

```bash
git clone https://github.com/aimadkouchaid/emnist-character-recognizer.git
cd emnist-character-recognizer
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5001, upload a photo of a single character, and click **Predict**.

## Retrain

```bash
pip install tensorflow tensorflow-datasets
python model_training/model.py
```

This prints the test accuracy at the end and saves new weights to `weights_emnist.npz`.

## Project structure

```
app.py                     Flask app and image preparation
model_training/model.py    Network, training and evaluation
weights_emnist.npz         Trained weights
templates/index.html       Upload page
screenshots/               Images used in this README
requirements.txt           Packages needed to run the app
```

## Limitations

- Some characters look almost the same in EMNIST (0/O, 1/I/l, S/s, C/c), so mistakes between them are expected.
- The app reads one character at a time, not words.

## Author

**Aimad Kouchaid**, Software Engineering student at Shandong University of Science and Technology
[GitHub](https://github.com/aimadkouchaid) · [LinkedIn](https://www.linkedin.com/in/aimadkouchaid/)
