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
    pass
    

if __name__ == '__main__':
    main()