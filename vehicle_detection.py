import cv2
import numpy as np


class VehicleCounter:
    def __init__(self, min_contour_area=800, line_position_ratio=0.6):
        # MOG2 background subtractor: builds a model of the "empty road"
        # and flags anything different (i.e. moving vehicles) as foreground.
        self.back_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=True
        )
        self.min_contour_area = min_contour_area
        self.line_position_ratio = line_position_ratio  # counting line height (0-1 of frame)
        self.count = 0
        self._tracked_centroids = []  # simple centroid memory to avoid double counting

    def detect_frame(self, frame):
        """
        Process a single BGR frame.
        Returns: (annotated_frame, current_vehicle_count_in_frame)
        """
        fg_mask = self.back_sub.apply(frame)
        # Remove shadows (MOG2 marks shadows as grey ~127, keep only solid fg=255)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        # Morphological clean-up to remove noise & fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        annotated = frame.copy()
        h, w = frame.shape[:2]
        line_y = int(h * self.line_position_ratio)
        cv2.line(annotated, (0, line_y), (w, line_y), (0, 255, 255), 2)

        current_frame_count = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_contour_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            cx, cy = x + bw // 2, y + bh // 2
            current_frame_count += 1

            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

            # Count a vehicle once when its centroid crosses the line
            if (line_y - 5) <= cy <= (line_y + 5):
                if not self._near_existing(cx, cy):
                    self.count += 1
                    self._tracked_centroids.append((cx, cy))

        # forget old centroids so the same still car doesn't re-trigger forever
        self._tracked_centroids = self._tracked_centroids[-30:]

        cv2.putText(
            annotated, f"Vehicles in frame: {current_frame_count}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )
        cv2.putText(
            annotated, f"Total crossed: {self.count}",
            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )
        return annotated, current_frame_count

    def _near_existing(self, cx, cy, threshold=25):
        for (px, py) in self._tracked_centroids:
            if abs(px - cx) < threshold and abs(py - cy) < threshold:
                return True
        return False


def process_video(video_path, output_path=None, show_progress=True):
    """
    Run vehicle detection over an entire video file.
    Returns a list of per-frame vehicle counts (useful as real-world queue
    density input to the traffic simulator / RL agent).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    counter = VehicleCounter()
    per_frame_counts = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, n = counter.detect_frame(frame)
        per_frame_counts.append(n)
        if writer:
            writer.write(annotated)
        frame_idx += 1
        if show_progress and total_frames and frame_idx % max(1, total_frames // 10) == 0:
            print(f"  processed {frame_idx}/{total_frames} frames "
                  f"({100*frame_idx//total_frames}%)")

    cap.release()
    if writer:
        writer.release()

    return {
        "per_frame_counts": per_frame_counts,
        "total_crossed": counter.count,
        "frames_processed": frame_idx,
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python vehicle_detection.py <video_path> [output_path]")
        sys.exit(1)
    video_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "annotated_output.mp4"
    result = process_video(video_path, output_path)
    print(f"Total unique vehicles crossed the counting line: {result['total_crossed']}")
    print(f"Average vehicles per frame: {np.mean(result['per_frame_counts']):.2f}")
