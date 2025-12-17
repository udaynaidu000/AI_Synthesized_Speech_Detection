# AI-Synthesized Speech Detection

## Project Overview
This project focuses on detecting AI-generated (synthetic) speech and distinguishing it from human speech using machine learning and deep learning techniques.

## Techniques Used
- MFCC features
- Prosodic rhythm features
- Support Vector Machine (SVM)
- Convolutional Neural Network (CNN)

## Tools & Technologies
- Python
- Librosa
- NumPy, Pandas
- Scikit-learn
- TensorFlow / Keras
- OpenCV
- Matplotlib, Seaborn

## Models
- SVM – Primary model
- CNN – Experimental spectrogram-based model

## How to Run
1. Run feature extraction notebooks:
   - MFCCs_Spectro.ipynb
   - Prosodic.ipynb
   - Pitch.ipynb
2. Train and evaluate SVM using:
   - SVM_2.ipynb
3. CNN notebook is optional:
   - CNN_T1.ipynb

## Output
- Trained SVM model (.pkl)
- Evaluation metrics
- Confusion matrix and plots

## Author
Chunduri Uday Krishna  
B.Tech – Computer Science and Engineering
