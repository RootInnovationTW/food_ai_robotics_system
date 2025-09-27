import cv2
import numpy as np

class FoodVision:
    def preprocess_image(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blur, 50, 150)
        return edges

    def detect_contours(self, processed):
        contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return None
        return max(contours, key=cv2.contourArea)

    def extract_features(self, contour):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        x,y,w,h = cv2.boundingRect(contour)
        aspect_ratio = w/h if h>0 else 0
        return np.array([area, perimeter, aspect_ratio])
