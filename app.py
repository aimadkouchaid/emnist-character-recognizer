import base64
import io

import numpy as np
from flask import Flask, render_template, request
from PIL import Image, ImageOps

from model_training.model import CLASSES, forward, load_weights

app = Flask(__name__)
load_weights()


def image_to_matrix(file):
    img = ImageOps.exif_transpose(Image.open(file)).convert("L")
    a = np.asarray(img, dtype=np.float32)

    if np.median(a) > 127:
        a = 255 - a

    a[a < a.max() * 0.4] = 0

    rows = np.where(a.max(axis=1) > 0)[0]
    cols = np.where(a.max(axis=0) > 0)[0]
    if len(rows) == 0:
        raise ValueError("No character found in the image")
    a = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    char = Image.fromarray(a.astype(np.uint8))
    h, w = a.shape
    scale = 24.0 / max(h, w)
    char = char.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(char, ((28 - char.width) // 2, (28 - char.height) // 2))

    return np.asarray(canvas, dtype=np.float32) / 255.0


def matrix_to_png(m):
    img = Image.fromarray((m * 255).astype(np.uint8)).resize((140, 140), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            error = "Please choose an image."
        else:
            try:
                matrix = image_to_matrix(file)
                *_, probs = forward(matrix.reshape(1, 784))
                probs = probs[0]
                result = {
                    "label": CLASSES[int(np.argmax(probs))],
                    "confidence": float(probs.max() * 100),
                    "preview": matrix_to_png(matrix),
                }
            except Exception as e:
                error = f"Could not process the image: {e}"
    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(port=5001, debug=True, use_reloader=False)