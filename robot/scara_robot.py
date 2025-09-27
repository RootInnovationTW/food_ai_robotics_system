import numpy as np
import time

class SCARARobot:
    def __init__(self, L1=200, L2=150):
        self.L1, self.L2 = L1, L2

    def forward_kinematics(self, theta1, theta2):
        x = self.L1*np.cos(theta1) + self.L2*np.cos(theta1+theta2)
        y = self.L1*np.sin(theta1) + self.L2*np.sin(theta1+theta2)
        return np.array([x,y])

    def move_to(self, target_pos):
        print(f"🤖 SCARA 移動到 {target_pos} ...")
        time.sleep(0.5)
