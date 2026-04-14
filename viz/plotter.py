import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def pastel_color(alpha=0.4):
    """
    alpha가 작을수록 더 연한 색
    """
    c_rand = np.random.rand(3)
    c_pastel = alpha * c_rand + (1 - alpha) * np.ones(3)
    return c_pastel

class Plotter:
    def __init__(self):
        self.fig, self.ax = plt.subplots()

    def plot(self, bay, blocks, seed=42, method=""):
        max_x = 0
        max_y = 0

        if seed is not None:
            np.random.seed(seed)

        bay_rect = patches.Rectangle((0, 0), bay.width, bay.height, fill=False)
        self.ax.add_patch(bay_rect)

        for (x, y, w, l) in blocks:
            color = pastel_color(alpha=0.4)
            rect = patches.Rectangle(
                (x, y),
                w,
                l,
                facecolor=color,
                edgecolor='black',
                linewidth=1)
            self.ax.add_patch(rect)

            max_x = max(max_x, x + w)
            max_y = max(max_y, y + l)

        self.ax.set_xlim(0, max_x + 1)
        self.ax.set_ylim(0, max_y + 1)

        self.ax.set_aspect('equal')
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")

        # plt.grid(True)
        plt.title(method)
        plt.show()