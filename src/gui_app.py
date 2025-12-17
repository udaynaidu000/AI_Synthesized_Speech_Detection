# src/gui_app.py
"""
Simple Tkinter GUI for AI-synthesized vs Human speech classification.

Features:
- Load a WAV file from disk
- (Optional) Record a short audio clip using sounddevice (if installed)
- Run feature extraction (uses src.features.extract_all_features)
- Load models/svm_run1.pkl (expects {'model':..., 'scaler':...})
- Show predicted label and class probabilities

Run with (from project root, venv active):
    python -m src.gui_app
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import os
import joblib
import numpy as np
import time
from pathlib import Path

# Try to import recording libs; disable record if missing
try:
    import sounddevice as sd
    import soundfile as sf
    RECORDING_AVAILABLE = True
except Exception:
    RECORDING_AVAILABLE = False

# Import feature extractor from project
try:
    from src.features import extract_all_features
except Exception as e:
    # attempt relative import fallback
    from features import extract_all_features

# Globals
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "svm_run1.pkl"
TEMP_RECORD_PATH = PROJECT_ROOT / "temp_record.wav"
LABELS = ["human", "ai"]

class SpeechApp:
    def __init__(self, root):
        self.root = root
        root.title("AI vs Human Speech Detector")
        root.geometry("520x320")
        root.resizable(False, False)

        # Model
        self.model = None
        self.scaler = None
        self.loaded_model_path = None
        self.load_model_if_exists()

        # File path variable
        self.audio_path = tk.StringVar(value="No file selected")

        # UI Elements
        frm = tk.Frame(root, padx=12, pady=12)
        frm.pack(fill=tk.BOTH, expand=True)

        lbl = tk.Label(frm, text="AI-synthesized Speech Detection", font=("Helvetica", 14, "bold"))
        lbl.pack(pady=(0,10))

        path_frame = tk.Frame(frm)
        path_frame.pack(fill=tk.X, pady=(0,8))
        tk.Label(path_frame, text="Audio:").pack(side=tk.LEFT)
        self.path_label = tk.Label(path_frame, textvariable=self.audio_path, anchor="w", width=48, fg="blue")
        self.path_label.pack(side=tk.LEFT, padx=(6,0))

        btn_frame = tk.Frame(frm)
        btn_frame.pack(fill=tk.X, pady=(0,8))

        self.load_btn = tk.Button(btn_frame, text="Load WAV", width=14, command=self.on_load)
        self.load_btn.pack(side=tk.LEFT, padx=4)

        self.record_btn = tk.Button(btn_frame, text="Record 3s", width=14, command=self.on_record)
        self.record_btn.pack(side=tk.LEFT, padx=4)
        if not RECORDING_AVAILABLE:
            self.record_btn.config(state=tk.DISABLED, text="Record (install sounddevice)")

        self.predict_btn = tk.Button(btn_frame, text="Predict", width=14, command=self.on_predict)
        self.predict_btn.pack(side=tk.LEFT, padx=4)

        # Results
        res_frame = tk.Frame(frm, relief=tk.GROOVE, bd=1, padx=8, pady=8)
        res_frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(res_frame, text="Prediction", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.result_text = tk.Text(res_frame, height=6, state=tk.DISABLED)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # Status bar
        self.status = tk.StringVar(value="Model: " + (str(self.loaded_model_path) if self.loaded_model_path else "NOT FOUND"))
        tk.Label(root, textvariable=self.status, bd=1, relief=tk.SUNKEN, anchor="w").pack(side=tk.BOTTOM, fill=tk.X)

    def load_model_if_exists(self):
        if MODEL_PATH.exists():
            try:
                data = joblib.load(MODEL_PATH)
                self.model = data["model"]
                self.scaler = data["scaler"]
                self.loaded_model_path = MODEL_PATH
            except Exception as e:
                self.model = None
                self.scaler = None
                self.loaded_model_path = None
                print("Error loading model:", e)
        else:
            self.model = None
            self.scaler = None
            self.loaded_model_path = None

    def on_load(self):
        p = filedialog.askopenfilename(title="Select WAV file", filetypes=[("WAV files","*.wav *.WAV"),("All files","*.*")])
        if p:
            self.audio_path.set(p)

    def on_record(self):
        # Record 3 seconds at 22050 Hz, mono
        if not RECORDING_AVAILABLE:
            messagebox.showerror("Record unavailable", "sounddevice not installed.")
            return

        def _rec():
            try:
                fs = 22050
                sec = 3
                self.set_status("Recording...")
                data = sd.rec(int(sec*fs), samplerate=fs, channels=1)
                sd.wait()
                sf.write(str(TEMP_RECORD_PATH), data, fs)
                self.audio_path.set(str(TEMP_RECORD_PATH))
                self.set_status("Recorded to " + str(TEMP_RECORD_PATH))
            except Exception as e:
                messagebox.showerror("Recording error", str(e))
                self.set_status("Recording failed")

        threading.Thread(target=_rec, daemon=True).start()

    def on_predict(self):
        path = self.audio_path.get()
        if not path or path == "No file selected":
            messagebox.showwarning("No file", "Please load or record a WAV file first.")
            return
        if not os.path.exists(path):
            messagebox.showerror("File not found", f"{path} does not exist.")
            return
        if self.model is None or self.scaler is None:
            messagebox.showerror("Model missing", "Trained model not found in models/svm_run1.pkl")
            return

        # Run prediction in background (may take a second)
        def _pred():
            try:
                self.set_status("Extracting features...")
                feat = extract_all_features(path)
                X = self.scaler.transform([feat])
                self.set_status("Running model...")
                pred = self.model.predict(X)[0]
                proba = self.model.predict_proba(X)[0].tolist() if hasattr(self.model, "predict_proba") else []
                label = LABELS[pred] if pred < len(LABELS) else str(pred)
                text = f"File: {path}\nPrediction: {label}\nProbabilities: {proba}\nTime: {time.ctime()}\n"
                self._append_result(text)
                self.set_status("Done")
            except Exception as e:
                self._append_result("ERROR: " + str(e))
                self.set_status("Error during prediction")

        threading.Thread(target=_pred, daemon=True).start()

    def _append_result(self, txt):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.insert(tk.END, txt + "\n")
        self.result_text.see(tk.END)
        self.result_text.config(state=tk.DISABLED)

    def set_status(self, s):
        self.status.set(s)

def main():
    root = tk.Tk()
    app = SpeechApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
