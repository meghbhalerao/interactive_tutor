import cv2
import numpy as np
import torch  # noqa: F401  (imported first so its bundled CUDA/cuDNN libs can be found by onnxruntime)
import onnxruntime as ort
from rtmlib import Wholebody

ort.preload_dlls()

import src.domains.cldc.geometry as gm
from src.reader import Reader

# COCO-WholeBody (133 keypoints): body 0-16, feet 17-22, face 23-90, left hand 91-111, right hand 112-132.
# The 21 hand points use the same order as MediaPipe (wrist, then 4 points per finger: thumb, index, middle, ring, pinky).
LEFT_HAND_START = 91
RIGHT_HAND_START = 112

# COCO-17 index -> MediaPipe pose index, so the sterile field code can keep using PoseLandmark
COCO_TO_MP = {
    0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16,
    11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28,
}

COCO_LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


class RTMW:
    """Drop-in replacement for MediaPipe (same attributes and methods), using RTMW whole-body pose from rtmlib.

    A person detector finds the body box, then RTMW predicts body and both hands from that box, so there is no separate palm detector.
    """

    def __init__(self, mode="balanced", kpt_threshold=0.3, device="cuda") -> None:
        self.model = Wholebody(to_openpose=False, mode=mode, backend="onnxruntime", device=device)
        self.kpt_threshold = kpt_threshold

        self.pose_number_of_keypoints = 33
        self.hands_number_of_keypoints = 21
        self.pose_keypoints_image_coordinates = np.empty((self.pose_number_of_keypoints,), dtype=gm.Point2D)
        self.pose_keypoints_camera_coordinates = np.empty((self.pose_number_of_keypoints,), dtype=gm.Point3D)
        self.hands_keypoints_image_coordinates = np.empty((2, self.hands_number_of_keypoints), dtype=gm.Point2D)
        self.hands_keypoints_camera_coordinates = np.empty((2, self.hands_number_of_keypoints), dtype=gm.Point3D)

        self.keypoints = None  # (133, 2) pixels of the chosen person
        self.scores = None  # (133,)
        self.human_found = False
        self.human_hands_found = False

    def _to_camera(self, xy, depth_frame, reader: Reader):
        """Pixel (x, y) -> (Point2D, Point3D or None). Points outside the frame get no depth."""
        h, w = depth_frame.shape
        x, y = int(round(xy[0])), int(round(xy[1]))
        if not (0 <= x < w and 0 <= y < h):
            return None, None
        p2 = gm.Point2D([np.int32(x), np.int32(y)])
        z_c = reader.get_pixel_depth(depth_frame, p2)
        p3 = gm.unprojectPoint(p2, z_c, reader.new_camera_matrix) if z_c > 0 else None
        return p2, p3

    def estimate_pose(self, color_frame, depth_frame, reader: Reader, timestamp_ms):
        """Runs RTMW once and fills the 33-slot body arrays (MediaPipe indices). The hand arrays are filled in estimate_hands.
        timestamp_ms is unused; it is only kept so the signature matches MediaPipe."""
        self.pose_keypoints_image_coordinates = np.empty((self.pose_number_of_keypoints,), dtype=gm.Point2D)
        self.pose_keypoints_camera_coordinates = np.empty((self.pose_number_of_keypoints,), dtype=gm.Point3D)
        self.human_found = False
        self.keypoints, self.scores = None, None

        keypoints, scores = self.model(color_frame)
        if len(keypoints) == 0:
            return

        # several people: keep the one with the best mean body score
        best = int(np.argmax(scores[:, :17].mean(axis=1)))
        self.keypoints, self.scores = keypoints[best], scores[best]

        for coco_idx, mp_idx in COCO_TO_MP.items():
            if self.scores[coco_idx] < self.kpt_threshold:
                continue
            p2, p3 = self._to_camera(self.keypoints[coco_idx], depth_frame, reader)
            self.pose_keypoints_image_coordinates[mp_idx] = p2
            self.pose_keypoints_camera_coordinates[mp_idx] = p3
        self.human_found = True

    def estimate_hands(self, color_frame, depth_frame, reader: Reader, timestamp_ms):
        """Fills the hand arrays from the result computed in estimate_pose (call that first on the same frame)."""
        self.hands_keypoints_image_coordinates = np.empty((2, self.hands_number_of_keypoints), dtype=gm.Point2D)
        self.hands_keypoints_camera_coordinates = np.empty((2, self.hands_number_of_keypoints), dtype=gm.Point3D)
        self.human_hands_found = False
        if self.keypoints is None:
            return

        for hand_idx, start in enumerate((LEFT_HAND_START, RIGHT_HAND_START)):
            for k in range(self.hands_number_of_keypoints):
                if self.scores[start + k] < self.kpt_threshold:
                    continue
                p2, p3 = self._to_camera(self.keypoints[start + k], depth_frame, reader)
                self.hands_keypoints_image_coordinates[hand_idx][k] = p2
                self.hands_keypoints_camera_coordinates[hand_idx][k] = p3
                self.human_hands_found = True

    def draw_skeleton(self, frame):
        if self.keypoints is None:
            return frame
        ok = self.scores >= self.kpt_threshold
        for a, b in COCO_LIMBS:
            if ok[a] and ok[b]:
                cv2.line(frame, tuple(self.keypoints[a].astype(int)), tuple(self.keypoints[b].astype(int)), (0, 255, 0), 2)
        for start in (LEFT_HAND_START, RIGHT_HAND_START):
            for a, b in HAND_EDGES:
                if ok[start + a] and ok[start + b]:
                    cv2.line(frame, tuple(self.keypoints[start + a].astype(int)), tuple(self.keypoints[start + b].astype(int)), (0, 165, 255), 2)
            for k in range(self.hands_number_of_keypoints):
                if ok[start + k]:
                    cv2.circle(frame, tuple(self.keypoints[start + k].astype(int)), 3, (0, 0, 255), -1)
        return frame

    def close(self):
        pass
