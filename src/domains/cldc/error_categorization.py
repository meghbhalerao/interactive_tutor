import random

import numpy as np
import sys
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import os
import json
import glob
import sys


import torch
from transformers import AutoImageProcessor, AutoModel
from transformers.image_utils import load_image
from torchcodec.decoders import VideoDecoder

from src.domains.cldc.sterile_field import rule_to_idx
from src.models.classifier import PassiveClassifier, PassiveClassifierVLM
from src.utils.utils import oh_encode_categories

import torch


error_types = ["mistake", "slip"]  # slip includes lapse (both are execution failures)
idx_to_rule = {1: "hbt", 2: "ra", 3: "tb", 4: "oib"}


class Human:
    def __init__(self, rule_error_profile):
        self.rule_error_profile = rule_error_profile


def passive_categorization(passive_clf, feat_vec, context_frames = None):
    device = next(passive_clf.parameters()).device
    error_feat = torch.as_tensor(feat_vec, dtype=torch.float32, device=device)
    return passive_clf(error_feat)



class ErrorDataset(Dataset):
    """One sample per (violation, phase, intervention) entry at the given timestamps.
    Features: one-hot rule + [timestamp, phase, intervention]; label: human's true error profile.
    """

    def __init__(self, dataset_path, human_profile_types, feature_params, pose_history_size = 0, use_error_events = True, device = 'cuda', extract_img_batch_size = 32):


        self.dataset_path = dataset_path
        self.human_profile_types = human_profile_types

        self.use_rule_features = feature_params.use_rule_features
        self.use_pose_features = feature_params.use_pose_features
        self.use_err_duration_feat = feature_params.use_err_duration_feat
        self.use_phase_feat = feature_params.use_phase_feat
        self.use_intervention_feat = feature_params.use_intervention_feat
        self.pose_history_size = pose_history_size
        self.use_time_elapsed_feat = feature_params.use_time_elapsed_feat

        self.feats, self.labels = [], []

        self.pretrained_model_name = feature_params.pretrained_img_feat_name
        self.extract_img_batch_size = extract_img_batch_size

        if feature_params.pretrained_img_feat_name is not None:
            self.processor = AutoImageProcessor.from_pretrained(self.pretrained_model_name)
            self.image_feat_extractor = AutoModel.from_pretrained(self.pretrained_model_name, device_map=device)

        if use_error_events:
            print("note: using error events, rather than every error frame for training the error classification model!")


        for human_profile_type in self.human_profile_types:
            human_profile_path = os.path.join(self.dataset_path, human_profile_type)
            human_profile =  json.load(open(os.path.join(human_profile_path, human_profile_type + ".json"),  encoding='utf-8'))

            for human_recording_dir in os.listdir(human_profile_path):
                recording_path = os.path.join(human_profile_path, human_recording_dir)
                recording_video_path = os.path.join(recording_path, 'realtime_raw.mp4')


                if not os.path.isdir(recording_path):
                    continue

                if use_error_events:
                    (error_report_path,) = glob.glob(os.path.join(recording_path, "error_event*.pkl"))
                    with open(error_report_path, "rb") as f:
                        error_report = pickle.load(f)
                    # modify this to match the data structure of the error report path - this is a stopgap measure, we can think how to handle this later - TODO - later for me
                    x = {}
                    for k, v in error_report.items():
                        if k not in x:
                            x[k] = {}
                        for y in v:
                            x[k][(y, 0, 0)] = None
                    error_report = x
                else:
                    (error_report_path,) = glob.glob(os.path.join(recording_path, "error_report_rule_only*.pkl"))

                    with open(error_report_path, "rb") as f:
                        error_report = pickle.load(f)


                timestamps = sorted(error_report.keys())
     
                # open the video once and decode all needed frames in one batch
                if feature_params.pretrained_img_feat_name is not None:
                    decoder = VideoDecoder(recording_video_path)
                    self.total_duration = decoder.metadata.num_frames
                    
                    feat_save_path = os.path.join(recording_path, feature_params.pretrained_img_feat_name.replace('/', '_') + ".pickle")
                    if os.path.exists(feat_save_path):
                        print(f"loading {feature_params.pretrained_img_feat_name} features from {feat_save_path}")
                        with open(feat_save_path, "rb") as f:
                            img_feats = pickle.load(f)

                    else:
                        print(f"extracting frame features using {self.pretrained_model_name}")
                        img_feats = self.get_img_feats(decoder, timestamps)
                        print(f"saving {feature_params.pretrained_img_feat_name} to {feat_save_path}")
                        with open(feat_save_path, "wb") as f:
                            pickle.dump(img_feats, f)
                
                else:
                    img_feats = None

                for tstamp in timestamps:
                    for violation, phase, intervention in error_report[tstamp].keys():
                        if img_feats is not None:
                            feat_vec = self.get_feat_vec(violation, phase, intervention, tstamp, img_feats[tstamp])
                        else:
                            feat_vec = self.get_feat_vec(violation, phase, intervention, tstamp)

                        self.feats.append(torch.as_tensor(feat_vec, dtype=torch.float32))
                        self.labels.append(torch.as_tensor(human_profile[violation], dtype=torch.float32))


    def get_img_feats(self, decoder, frame_indices):
        """Decode the frames at frame_indices and return {frame_idx: pooled image feature (np array)}."""
        img_feats = {}
        for start in range(0, len(frame_indices), self.extract_img_batch_size):
            batch_indices = [int(t) for t in frame_indices[start:start + self.extract_img_batch_size]]
            frames = decoder.get_frames_at(indices=batch_indices).data  # (N, C, H, W) uint8
            inputs = self.processor(images=list(frames), return_tensors="pt").to(self.image_feat_extractor.device)
            with torch.inference_mode():
                outputs = self.image_feat_extractor(**inputs)
            pooled = outputs.pooler_output.float().cpu().numpy()  # (N, D)
            for idx, feat in zip(frame_indices[start:start + self.extract_img_batch_size], pooled):
                img_feats[idx] = feat
        return img_feats


    def get_feat_vec(self, violation, phase, intervention, tstamp, img_feat = None):

        rule_idx = (rule_to_idx[violation] - 1)  
        feat_list = []
        if self.use_rule_features:
            feat_list.append(oh_encode_categories(rule_idx, len(rule_to_idx)))
        
        if self.use_intervention_feat:
            feat_list.append(intervention)
        if self.use_pose_features:
            pass
        if self.use_phase_feat:
            feat_list.append(phase)
        if self.use_time_elapsed_feat:
            feat_list.append(tstamp/self.total_duration)

        if img_feat is not None:
            feat_list.append(img_feat)

        return np.concatenate([np.atleast_1d(f) for f in feat_list])


    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        return self.feats[i], self.labels[i]


def active_categorization(
    passive_clf,
    human_profile,
    error_report,
    total_duration,
    query_mode="random",
    num_queries=5,
    batch_size=8,
    num_epochs=1,
):

    if query_mode == "random":
        violating_timestamps = [t for t, v in error_report.items() if v]
        tqueries = random.sample(
            violating_timestamps, min(num_queries, len(violating_timestamps))
        )
    else:
        raise ValueError(f"Query mode {query_mode} not yet implemented!")

    queried = set(tqueries)
    
    other_timestamps = [t for t in error_report if t not in queried]
    optimizer = torch.optim.Adam(passive_clf.parameters(), lr=1e-3)

    # compute error prediction accuracy before training (on held-out timestamps)
    acc_before = error_accuracy(
        passive_clf, human_profile, error_report, other_timestamps, total_duration
    )

    print(f"accuracy before training: {acc_before:.3f}")

    # dataloader over the queried timestamps
    dataset = ErrorDataset(error_report, human_profile, tqueries, total_duration)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    device = next(passive_clf.parameters()).device
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for feats, labels in loader:
            pred_error_label = passive_clf(feats.to(device))
            loss = F.cross_entropy(pred_error_label, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * feats.size(0)
        print(f"epoch {epoch + 1}/{num_epochs} loss: {epoch_loss / len(dataset)}")

    # compute error prediction accuracy after training (on held-out timestamps)
    acc_after = error_accuracy(passive_clf, human_profile, error_report, other_timestamps, total_duration)

    print(f"accuracy after training: {acc_after:.3f}")

    return acc_before, acc_after


def main():
    x = PassiveClassifierVLM()
    out = x.forward(
        prompt="Describe the video in one sentence only.",
        video_path="/home/mb230/projects/interactive_tutor/results/cldc/example_human1/realtime_raw.mp4",
    )
    print(out)


if __name__ == "__main__":
    main()
