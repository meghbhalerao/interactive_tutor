import argparse
import random

import av
import numpy as np
import torch
from PIL import Image
from skimage.util import montage
from sentence_transformers import SentenceTransformer
import os
import pickle

from src.domains.cldc.sterile_field import (
    rule_to_idx,
)

class H264Writer:
    # Drop-in for cv2.VideoWriter that writes H.264 (viewable in VS Code). OpenCV's mp4v is not.
    def __init__(self, path, fps, size, crf=18):
        w, h = size
        self.container = av.open(path, mode="w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=int(round(fps)))
        self.stream.width = w
        self.stream.height = h
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": str(crf)}

    def write(self, frame_bgr):
        frame = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def release(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def parse_args():
    # 'verbose' draws the skeletal tracks and rule violations on the display; 'silent' shows the live feed without them
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["cldc"], default="cldc")
    parser.add_argument("--notification", choices=["verbose", "silent"], default="verbose")
    # 'train' skips detection/classification and only trains on --error-report-path-train + --dataset-dir
    parser.add_argument("--mode",choices=["realtime", "offline_mp4", "train"], default="realtime")
    # needed by realtime / offline_mp4, not by train
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--human-profile-path", type=str, default=None)
    parser.add_argument("--eval-phase", choices = ["passive", "active", "tutor"], type=str, default=None)
    # train: folder with the student profiles (human_*_profile/human_*_profile.json); None = data/<domain>
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--model-path", type=str, default="/home/mb230/projects/adaptive_skill/assets/mediapipe_models/pose_landmarker.task")
    parser.add_argument("--hand-model-path", type=str, default="/home/mb230/projects/adaptive_skill/assets/mediapipe_models/hand_landmarker.task")
    # error report that train() loads (frame -> {(rule, phase, intervention): ...})
    parser.add_argument("--error-report-path-train", type=str, default=None)
    # offline_mp4 only: process just the clip [start-s, end-s) of the recording, in seconds (None = open-ended)
    parser.add_argument("--start-s", type=float, default=None)
    parser.add_argument("--end-s", type=float, default=None)
    parser.add_argument("--active-query-mode", type=str, default="random")
    parser.add_argument("--active-num-queries", type=int, default=5)
    parser.add_argument("--active-num-epochs", type=int, default=10)
    parser.add_argument("--classifier-function", choices=["linear", "counts_based", "vlm"], default="linear")
    # ErrorDataset features (all off by default; the one-hot rule is always used)
    parser.add_argument("--use-pose-features", action="store_true", default=False)
    parser.add_argument("--use-err-duration-feat", action="store_true", default=False)
    parser.add_argument("--use-phase-feat", action="store_true", default=False)
    parser.add_argument("--use-intervention-feat", action="store_true", default=False)
    parser.add_argument("--use-time-elapsed-feat", action="store_true", default=False)
    # treat a run of consecutive error frames as one single error event
    parser.add_argument("--use-error-events", action="store_true", default=False)
    # number of past pose frames used as features (0 = none)
    parser.add_argument("--pose-history-size", type=int, default=0)
    # text file holding the prompt for the VLM classifier (only used with --classifier-function vlm)
    parser.add_argument("--prompt-path", type=str, default=None)
    # train(): fraction of student profiles (data/<domain>/human_*_profile/human_*_profile.json) used for training / testing
    parser.add_argument("--train-frac", type=float, default=0.75)
    parser.add_argument("--test-frac", type=float, default=0.25)
    parser.add_argument("--num-epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--pose-backend",choices=["mediapipe", "rtmw"], default="rtmw")
    parser.add_argument("--rtmw-mode", choices=["performance", "balanced", "lightweight"], default="balanced")
    parser.add_argument("--rtmw-kpt-threshold", type=float, default=0.3)
    # hand model only; lower these if gloved hands are not detected
    parser.add_argument("--min-hand-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-hand-presence-confidence", type=float, default=0.5)
    parser.add_argument("--min-hand-tracking-confidence", type=float, default=0.5)
    # realtime only: seconds to wait after the RealSense starts, so exposure and depth stabilize before capture
    parser.add_argument("--camera-warmup-s", type=float, default=0.0)
    # also save per-frame landmarks to pose.npz
    parser.add_argument("--save-pose", action="store_true", default=False)
    parser.add_argument("--train-acc-compute-freq", type = int, default=20)
    parser.add_argument("--test-acc-compute-freq", type = int, default=20)
    parser.add_argument("--test-loss-compute-freq", type = int, default=20)

    return parser.parse_args()


def set_global_seed(seed: int = 0):
    """Seed python, numpy and torch (CPU + CUDA) for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def oh_encode_categories(cat_idx, tot_cat):
    """Return a one-hot numpy vector of length tot_cat with a 1 at cat_idx."""
    if not 0 <= cat_idx < tot_cat:
        raise ValueError(f"cat_idx {cat_idx} out of range for {tot_cat} categories")
    encoding = np.zeros(tot_cat, dtype=np.float32)
    encoding[cat_idx] = 1.0
    return encoding


def make_montage(image_list, montage_save_path, montage_dims):
    """Tile RGB PIL images into a (rows, cols) grid and save it to montage_save_path."""
    grid = montage(np.stack([np.asarray(img) for img in image_list]), grid_shape=montage_dims, channel_axis=-1)
    Image.fromarray(grid).save(montage_save_path)
    return grid


def extract_features(video_path):
    model = SentenceTransformer("google/embeddinggemma-2")




def main():
    error_events("/home/mb230/projects/interactive_tutor/data/cldc/human_00_profile/example_human_bq_trial0000/error_report_rule_only_s0_e222.867.pkl")
    

if __name__ == '__main__':
    main()