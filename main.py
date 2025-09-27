import numpy as np
import cv2
from ai_models.ml_models import models
from vision.food_vision import FoodVision
from robot.scara_robot import SCARARobot

class FoodProcessingSystem:
    def __init__(self):
        self.vision = FoodVision()
        self.robot = SCARARobot()

    def process(self, image, sensor_data):
        processed = self.vision.preprocess_image(image)
        contour = self.vision.detect_contours(processed)
        if contour is None:
            print("❌ 未檢測到食品")
            return
        features = self.vision.extract_features(contour)
        print(f"✅ 視覺特徵: {features}")
        self.robot.move_to([300,100] if np.mean(sensor_data) > 5 else [100,300])

if __name__ == "__main__":
    system = FoodProcessingSystem()
    img = np.random.randint(0,255,(480,640,3),dtype=np.uint8)
    sensor_data = [7.5, 6.8, 3.0]
    system.process(img, sensor_data)
