import numpy as np


class Robot:
    def __init__(self, start_x, start_y):
        self.pos = np.array([start_x, start_y], dtype=float)
        self.state = "SEARCH"
        self.cast_dir = 1  # 1 = Right, -1 = Left

    def decide_move(self, concentration):
        step_size = 1.0
        move = [0, 0]

        # Algorithm: Moth-Inspired Surge-Cast
        # 1. SURGE (Found Plume)
        if concentration > 0.1:
            self.state = "TRACK"
            move = [0, step_size]  # Move Up (Surge towards source)

        # 2. CAST (Just Lost Plume)
        elif self.state == "TRACK":
            self.state = "LOST"
            move = [self.cast_dir * step_size, 0]  # Start Casting

        # 3. SEARCH (Still Lost)
        elif self.state == "LOST":
            move = [self.cast_dir * step_size, 0]  # Keep Casting
            if np.random.rand() < 0.1:  # 10% chance to switch direction
                self.cast_dir *= -1

        # 4. RANDOM SEARCH (Start)
        else:
            move = np.random.uniform(-1, 1, 2)

        # Update position
        self.pos += move
        return self.pos