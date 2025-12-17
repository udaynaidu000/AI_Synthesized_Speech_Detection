# src/web_app.py
"""
Improved Flask Web App for AI vs Human Speech Detection.
- Upload WAV
- Audio playback
- Spectrogram preview
- Probability bars (Bootstrap)
Run: python -m src.web_app
Open: http://127.0.0.1:5000
"""

import os
import joblib
import numpy as np
from pathlib import Path
from flask import Flask, request, render_template_string, send_from_directory, url_for
from src.features import extract_all_features
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import uuid
import traceback

APP_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = APP_ROOT / "models" / "svm_run1.pkl"
UPLOAD_FOLDER = APP_ROOT / "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# HTML Template
HTML = """
<!doctype html>
<html>
<head>
  <title>AI vs Human Speech Detector</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
  <style>
    .prob-bar { height: 22px; border-radius: 6px; }
    .spec-img { max-width:100%; margin-top:10px; border-radius:6px; }
  </style>
</head>
<body class="bg-light">
<div class="container py-4">

<h3 class="mb-3">AI vs Human Speech Detector</h3>

<div class="card p-3">
  <form method="post" enctype="multipart/form-data">
    <label class="form-label">Upload WAV File</label>
    <input class="form-control" type="file" name="file" accept="audio/*">
    <button class="btn btn-primary mt-3" type="submit">Classify</button>
    <a href="/" class="btn btn-secondary mt-3">Reset</a>
  </form>

  {% if filename %}
  <div class="mt-3">
    <strong>Uploaded:</strong> {{filename}}
    <audio controls class="mt-2" src="{{audio_url}}"></audio>
  </div>
  {% endif %}

  {% if spectrogram_url %}
  <img src="{{spectrogram_url}}" class="spec-img" />
  {% endif %}

  {% if result %}
  <div class="card mt-3 p-3">
    <h5>Prediction: <span class="badge bg-info text-dark">{{result.pred}}</span></h5>

    <div class="mt-2">
      <div class="d-flex justify-content-between">
        <small>human</small><small>{{'%.1f' % (result.proba[0]*100)}}%</small>
      </div>
      <div class="progress">
        <div class="progress-bar bg-success" style="width: {{result.proba[0]*100}}%"></div>
      </div>
    </div>

    <div class="mt-2">
      <div class="d-flex justify-content-between">
        <small>ai</small><small>{{'%.1f' % (result.proba[1]*100)}}%</small>
      </div>
      <div class="progress">
        <div class="progress-bar bg-danger" style="width: {{result.proba[1]*100}}%"></div>
      </div>
    </div>

    <p class="text-muted small mt-2">Model: {{model_path}}</p>
  </div>
  {% endif %}

  {% if error %}
  <div class="alert alert-danger mt-3">{{error}}</div>
  {% endif %}
</div>

</div>
</body>
</html>
"""

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

# Load Model
MODEL = None
SCALER = None
if MODEL_PATH.exists():
    data = joblib.load(MODEL_PATH)
    MODEL = data["model"]
    SCALER = data["scaler"]

def make_spectrogram(wav_path, png_path):
    import librosa, librosa.display
    y, sr = librosa.load(wav_path, sr=22050)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)

    plt.figure(figsize=(6, 2.5))
    librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(png_path, bbox_inches="tight", pad_inches=0)
    plt.close()

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    filename = None
    audio_url = None
    spectrogram_url = None
    error = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file:
            error = "No file uploaded."
        else:
            try:
                # Save file
                uid = uuid.uuid4().hex[:8]
                fname = file.filename
                base = Path(fname).stem
                ext = Path(fname).suffix or ".wav"
                save_name = f"{base}_{uid}{ext}"
                save_path = os.path.join(app.config["UPLOAD_FOLDER"], save_name)
                file.save(save_path)

                filename = save_name
                audio_url = url_for("uploaded", filename=save_name)

                # Spectrogram
                spec_name = f"spec_{save_name}.png"
                spec_path = os.path.join(app.config["UPLOAD_FOLDER"], spec_name)
                make_spectrogram(save_path, spec_path)
                spectrogram_url = url_for("uploaded", filename=spec_name)

                # Classify
                if MODEL is None:
                    error = "Model not found. Train it first."
                else:
                    feat = extract_all_features(save_path)
                    X = SCALER.transform([feat])
                    pred = MODEL.predict(X)[0]
                    proba = MODEL.predict_proba(X)[0].tolist()

                    result = {
                        "pred": "human" if pred == 0 else "ai",
                        "proba": proba
                    }

            except Exception as e:
                error = f"Error: {e}\n\n{traceback.format_exc()}"

    return render_template_string(
        HTML,
        result=result,
        filename=filename,
        audio_url=audio_url,
        spectrogram_url=spectrogram_url,
        error=error,
        model_path=str(MODEL_PATH)
    )

@app.route("/uploads/<path:filename>")
def uploaded(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
