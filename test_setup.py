
import sys
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import matplotlib
import seaborn as sns
import sklearn
import scipy
import xgboost
import joblib

print("=" * 50)
print("INDIAN YOGA POSTURE DETECTION")
print("ENVIRONMENT VERIFICATION")
print("=" * 50)

libraries = {
    "Python": sys.version.split()[0],
    "OpenCV": cv2.__version__,
    "MediaPipe": mp.__version__,
    "NumPy": np.__version__,
    "Pandas": pd.__version__,
    "Matplotlib": matplotlib.__version__,
    "Seaborn": sns.__version__,
    "Scikit-learn": sklearn.__version__,
    "SciPy": scipy.__version__,
    "XGBoost": xgboost.__version__,
    "Joblib": joblib.__version__
}

for name, version in libraries.items():
    print(f"{name:15}: {version}")

print("=" * 50)
print("All libraries imported successfully!")
