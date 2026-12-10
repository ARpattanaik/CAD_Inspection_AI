from __future__ import annotations
import cv2
import numpy as np

def grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def enhanced_gray(image: np.ndarray) -> np.ndarray:
    gray = grayscale(image)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

def edges(image: np.ndarray) -> np.ndarray:
    gray = enhanced_gray(image)
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
