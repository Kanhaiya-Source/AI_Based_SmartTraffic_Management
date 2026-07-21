"""
generate_demo_video.py
-----------------------
Creates a short synthetic "traffic video" (moving rectangles = cars on a
road) so that vehicle_detection.py can be demonstrated end-to-end without
needing a real downloaded traffic-camera clip. Useful for offline demos,
labs without internet access, and automated testing.

Run: python generate_demo_video.py
Produces: assets/demo_traffic.mp4
"""

import cv2
import numpy as np


def generate(output_path="assets/demo_traffic.mp4", n_frames=200, fps=20,
             width=640, height=480, seed=42):
    rng = np.random.default_rng(seed)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    road_color = (60, 60, 60)
    lane_color = (255, 255, 255)

    # A handful of "cars" moving down the road at different speeds/lanes
    n_cars = 8
    lanes_x = np.linspace(120, width - 120, n_cars)
    speeds = rng.uniform(3, 7, size=n_cars)
    ys = rng.uniform(-height, 0, size=n_cars)
    car_w, car_h = 40, 70
    colors = [tuple(int(c) for c in rng.integers(50, 255, size=3)) for _ in range(n_cars)]

    for frame_idx in range(n_frames):
        frame = np.full((height, width, 3), road_color, dtype=np.uint8)

        # lane markings
        for lx in np.linspace(0, width, 5)[1:-1]:
            for dash_y in range(0, height, 40):
                cv2.line(frame, (int(lx), dash_y), (int(lx), dash_y + 20), lane_color, 2)

        for i in range(n_cars):
            ys[i] += speeds[i]
            if ys[i] > height + car_h:
                ys[i] = -car_h
                speeds[i] = rng.uniform(3, 7)

            x, y = int(lanes_x[i] - car_w / 2), int(ys[i])
            cv2.rectangle(frame, (x, y), (x + car_w, y + car_h), colors[i], -1)
            cv2.rectangle(frame, (x, y), (x + car_w, y + car_h), (0, 0, 0), 2)

        writer.write(frame)

    writer.release()
    print(f"Synthetic demo video written to {output_path} "
          f"({n_frames} frames @ {fps}fps)")


if __name__ == "__main__":
    generate()
