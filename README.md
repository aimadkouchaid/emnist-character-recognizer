# EMNIST Character Recognizer

Handwritten character recognition (0-9, A-Z, a-z) using a neural network built from scratch in NumPy, trained on EMNIST, with a Flask web app for uploading images.

<p>
  <img src="screenshots/screenshot1.png" width="48%">
  <img src="screenshots/screenshot2.png" width="48%">
</p>
<p>
  <img src="screenshots/screenshot3.png" width="48%">
  <img src="screenshots/screenshot4.png" width="48%">
</p>

## Model

Fully connected network: 784 → 512 → 256 → 62, ReLU + softmax, trained with mini-batch gradient descent on EMNIST ByClass.

## Run

```
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5001, upload a photo of a character, and click Predict.

## Retrain

```
pip install tensorflow tensorflow-datasets
python model_training/model.py
```

This saves new weights to `weights_emnist.npz`.

## Project structure

```
app.py
weights_emnist.npz
requirements.txt
templates/index.html
model_training/model.py
screenshots/
```

## Notes

Some characters look alike in EMNIST (0/O, 1/I/l, S/s, C/c), so a few mistakes are expected.