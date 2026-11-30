import hydra
import cv2
import pickle
import numpy as np
import wandb
from PIL import Image
from omegaconf import DictConfig
import os
import sys
import json
import time

from src.domains.cldc.sterile_field import (
    SterileField,
    draw_rules,
    draw_sterile_field,
    rule_to_idx,
)

from src.reader import Reader
from src.utils.mediapipe_utils import MediaPipe, colorize_depth, DEPTH_VIS_MAX
from src.utils.rtmpose_utils import RTMW

from src.utils.utils import H264Writer


# below are some config parameters
here = os.path.dirname(os.path.abspath(__file__))


class CLDCEvaluator:
    NUM_CONTEXT_BEFORE = 5  # context for the VLM = 10 frames before + violating frame + 10 after = 21
    NUM_CONTEXT_AFTER = 5

    def __init__(self, args):
        self.args = args

        self.fps = 30 # if args.mode == "realtime" else 15

        # one folder per rule; violating frames are saved as <rule>/<frame_idx>.png
        self.out_path = os.path.join(args.save_dir, "pose.npz")
        for rule in rule_to_idx:
            os.makedirs(os.path.join(args.save_dir, rule), exist_ok=True)

        self.video_path = os.path.join(args.save_dir, f"{args.mode}.mp4")

        self.idx_to_rule = {1: "hbt", 2: "ra", 3: "tb", 4: "oib"}
        os.makedirs(args.save_dir, exist_ok=True)
        self.error_dict = {}  # pass 2: frame -> {(rule, phase, intervention): classifier output}
        self.rule_report = {}  # pass 1: frame -> {(rule, phase, intervention): None}

        # the two modes differ only in where frames come from (and whether a window is shown)
        if args.mode == "realtime":
            self.reader = Reader("realtime", warmup_s=args.camera_warmup_s)
            self.sterile_field = SterileField()
            self.sterile_field.detect_manual("realtime", "rgb", reader=self.reader)
            # save sterile field
            sterile_field_path = os.path.join(args.save_dir, "sterile_field.pkl")
            with open(sterile_field_path, "wb") as file:
                pickle.dump(self.sterile_field, file)
            print(
                "sterile field created successfully!"
                + (
                    " Press q in the video window to quit."
                    if args.mode == "realtime"
                    else ""
                )
            )
            print(f"saved sterile field at {sterile_field_path}")

        elif args.mode == "offline_mp4":
            self.reader = Reader(args.mode, path=args.save_dir, start_s=args.start_s, end_s=args.end_s)
            # frame i of the clip is frame start_frame + i of the full recording (needed for the VLM context frames)
            self.start_frame, end_frame = self.reader.clip_frame_range()
            start_s = args.start_s if args.start_s is not None else 0
            end_s = args.end_s if args.end_s is not None else end_frame / self.fps


            self.error_report_path = os.path.join(
                args.save_dir, f"error_report_s{start_s:g}_e{end_s:g}.pkl")
            
            # pass 1 output: only the detected rule violations, no classification
            self.rule_report_path = os.path.join(
                args.save_dir, f"error_report_rule_only_s{start_s:g}_e{end_s:g}.pkl"
            )

            
            self.error_event_report_path = os.path.join(
                args.save_dir, f"error_event_s{start_s:g}_e{end_s:g}.pkl"
            )


            sterile_field_load_path = os.path.join(args.save_dir, "sterile_field.pkl")
            self.sterile_field = pickle.load(open(sterile_field_load_path, "rb"))

            print(f"loaded sterile field from {sterile_field_load_path}")
            print(f"Total number of frames in the reader is {self.reader.num_frames()}")

        else:
            raise ValueError(f"Mode {args.mode} not implemented/defined yet!")

        self.frames = self.reader.frames()

        # both backends expose the same attributes/methods, so the rest of the code does not care which one runs
        print(f"The pose detector being used is: {args.pose_backend}")

        if args.pose_backend == "rtmw":
            self.pose_detector = RTMW(args.rtmw_mode, args.rtmw_kpt_threshold, device=args.device)
        else:
            self.pose_detector = MediaPipe(
                args.model_path,
                args.hand_model_path,
                args.min_detection_confidence,
                args.min_tracking_confidence,
                args.min_hand_detection_confidence,
                args.min_hand_presence_confidence,
                args.min_hand_tracking_confidence,
            )

        self.viol_frames = {rule: 0 for rule in rule_to_idx}
        self.depth_frames = []
        self.ts, self.lms_cam = [], []  # only filled if args.save_pose

        if args.mode == "offline_mp4":
            print(f"Total number of frames in recorded video is {self.reader.num_frames()}")
            self.dur_ms = int(self.reader.num_frames() * 1000 / self.fps)
            print(f"Total video duration is {self.dur_ms} ms")

        # the whole raw video is decoded once (lazily) and sliced for every violation's context frames (VLM only)
        self.video_frames = None

        self.device = args.device

    def load_video_frames(self):
        """Decode the untouched recording (realtime_raw.mp4) into a list of BGR frames, once."""
        cap = cv2.VideoCapture(self.reader.mp4_rgb_path)
        assert cap.isOpened(), f"could not open {self.reader.mp4_rgb_path}"
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        return frames

    def get_context_frames(self, frame_index, before_num, after_num):
        """Return the BGR frames [frame_index - before_num, frame_index + after_num], clamped to the video bounds.

        Needs the complete recording, so it only works in offline_mp4 mode (in realtime the "after" frames don't exist yet).
        """
        if self.args.mode != "offline_mp4":
            raise NotImplementedError(
                "context frames need the full recording, so they are only available in offline_mp4 mode"
            )
        
        if self.video_frames is None:
            self.video_frames = self.load_video_frames()

        start = max(0, frame_index - before_num)
        end = min(len(self.video_frames), frame_index + after_num + 1)
        return self.video_frames[start:end]


    def eval_cldc_loop(self):
        """Pass 1: run pose estimation + rule checks on every frame and record only which rules are violated.

        Returns the rule report: frame -> {(rule, phase, intervention): None}. Frames with a human but no
        violation map to {}; frames without a human are left out.
        """

        num_detected = 0
        writer = None
        raw_writer = None
        depth_writer = None


        if self.args.eval_phase == "passive":
            print("doing passive evaluation")
            if self.args.mode == "realtime":
                cv2.namedWindow(
                    "realtime", cv2.WINDOW_NORMAL
                )  # WINDOW_NORMAL lets you drag the window corners to resize
                # saved once, before the loop; Reader's height_color/width_color are swapped, so the frame is (width=height_color, height=width_color)
                with open(
                    os.path.join(self.args.save_dir, "realtime_depth_info.json"), "w"
                ) as f:
                    json.dump(
                        dict(
                            fx=self.reader.new_camera_matrix[0, 0],
                            fy=self.reader.new_camera_matrix[1, 1],
                            ppx=self.reader.new_camera_matrix[0, 2],
                            ppy=self.reader.new_camera_matrix[1, 2],
                            width=self.reader.height_color,
                            height=self.reader.width_color,
                            distortion="none (color and depth both undistorted with new_camera_matrix)",
                            depth_scale_m_per_count=self.reader.depth_scale,
                            colormap="JET",
                            colormap_range_m=[0.0, DEPTH_VIS_MAX],
                            no_measurement="black (0,0,0)",
                        ),
                        f,
                        indent=2,
                    )
                # frame size from the reader (swapped, see above); the raw and depth videos share size and fps, so frame i of both is the same instant and pixel
                w, h = self.reader.height_color, self.reader.width_color
                raw_writer = H264Writer(
                    os.path.join(self.args.save_dir, "realtime_raw.mp4"),
                    self.fps,
                    (w, h),
                )
                depth_writer = H264Writer(
                    os.path.join(self.args.save_dir, "realtime_depth.mp4"),
                    self.fps,
                    (w, h),
                )
            try:
                for i, (_, frame_bgr, depth_raw) in enumerate(self.frames):
                    if i% 500 == 0:
                        print(f"Processing frame {i}")
                    if self.args.mode != "realtime":  
                        h, w = frame_bgr.shape[:2]
                    t_ms = int(i * 1000 / self.fps)
                    self.pose_detector.estimate_pose(frame_bgr, depth_raw, self.reader, t_ms)
                    self.pose_detector.estimate_hands(frame_bgr, depth_raw, self.reader, t_ms)

                    if self.args.save_pose:
                        self.ts.append(t_ms)
                        self.lms_cam.append(
                            np.array(
                                [
                                    np.full(3, np.nan) if p is None else p.unpack()
                                    for p in self.pose_detector.pose_keypoints_camera_coordinates
                                ]
                            )
                        )


                    if (
                        self.args.mode == "realtime"
                    ):  # save the untouched frame before any overlay is drawn
                        raw_writer.write(frame_bgr)
                        depth_writer.write(
                            colorize_depth(depth_raw * self.reader.depth_scale)
                        )
                        self.depth_frames.append(depth_raw)

                    violated = []

                    # for now the intervention and task phase both are just 0, i.e they are not used, but this is something that can be inferred from the video later on for such active sample selection
                    intervention = 0
                    task_phase = 0

                    contaminations = self.sterile_field.is_contaminated(self.pose_detector)

                    if not contaminations[0]:  # index 0 = no human found
                        num_detected += 1

                        self.rule_report[i] = {}
                        for rule, idx in rule_to_idx.items():
                            if contaminations[idx]: # if a violation is detected
                                self.viol_frames[rule] += 1
                                violated.append(rule)
                                # only record the violation here; classification happens in classify_errors (pass 2)
                                self.rule_report[i][(rule, task_phase, intervention)] = None


                    for rule in violated:
                        cv2.imwrite(os.path.join(self.args.save_dir, rule, f"{i}.png"), frame_bgr)


                    if self.args.notification == "verbose":
                        self.pose_detector.draw_skeleton(frame_bgr)
                        draw_rules(frame_bgr, self.sterile_field)
                    if self.args.mode == "realtime":
                        draw_sterile_field(frame_bgr, self.sterile_field, self.reader)

                    if writer is None:
                        writer = H264Writer(
                            self.video_path, self.fps, (w, h)
                        )
                        
                    writer.write(frame_bgr)

                    if self.args.mode == "realtime":
                        cv2.imshow("realtime", frame_bgr)
                        if cv2.waitKey(1) == ord("q"):
                            break
            finally:
                if num_detected:
                    scores = {k: 1 - v / num_detected for k, v in self.viol_frames.items()}
                    print(f"Frames with human detected: {num_detected}")
                    print(f"Number of frames violated for each rule is {self.viol_frames}")
                    print(f"Scores are {scores}")
                self.pose_detector.close()
                if self.args.mode == "offline_mp4":
                    with open(self.rule_report_path, "wb") as f:
                        pickle.dump(self.rule_report, f)
                    print(f"Saved rule-only error report to {self.rule_report_path}")
                if writer is not None:
                    writer.release()
                    print(f"Saved video to {self.video_path}")
                if raw_writer is not None:
                    raw_writer.release()
                if depth_writer is not None:
                    depth_writer.release()
                if self.args.mode == "realtime" and self.depth_frames:
                    # raw Z16 depth counts (T, H, W), frame i matches frame i of realtime_raw.mp4; read by offline_mp4
                    depth_path = os.path.join(self.args.save_dir, "depth_vals.npy")
                    np.save(depth_path, np.stack(self.depth_frames))
                    print(f"Saved depth to {depth_path}")
                if self.args.save_pose and self.ts:
                    np.savez(
                        self.out_path,
                        timestamps_ms=np.array(self.ts),
                        landmarks_cam_m=np.stack(self.lms_cam),
                    )  # (T, 33, 3): X, Y, Z in meters
                    print(f"Saved pose to {self.out_path}")

        return self.rule_report


    def error_events(self, error_data):
        if isinstance(error_data, (str, os.PathLike)):
            if not str(error_data).endswith((".pkl", ".pickle")):
                raise ValueError(f"error_data path must be a pickle file (.pkl/.pickle), got {error_data}")
            with open(error_data, "rb") as f:
                error_data = pickle.load(f)

        num_timestamps = len(error_data)
        print(f"number of timestamps is {num_timestamps}")

        viol_tstamp_dict = {key: np.zeros(num_timestamps) for key, val in rule_to_idx.items()}

        for tstamp, v in error_data.items():
            if v:
                for k1, _ in v.items():
                    viol = k1[0]
                    viol_tstamp_dict[viol][tstamp]  = 1

        viol_chunks = {key: [] for key, val in rule_to_idx.items()}
        
        for k, v in viol_tstamp_dict.items():
            # pad with 0 on both sides so every block has a rising and a falling edge
            edges = np.diff(np.concatenate([[0], v, [0]]))
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0] - 1  # inclusive end index
            for s, e in zip(starts, ends):
                viol_chunks[k].append({"start": int(s), "end": int(e), "tstamp": int((s + e) // 2)})

        error_event_dict = {}
        for k, v in viol_chunks.items():
            for event in v:
                if event['tstamp'] not in error_event_dict:
                    error_event_dict[event['tstamp']] = [k]
                else:
                    error_event_dict[event['tstamp']].append(k)

        with open(self.error_event_report_path, "wb") as f:
            pickle.dump(error_event_dict, f)
        print(f"Saved the error event dict at path {self.error_event_report_path}")
        return error_event_dict

    def eval_cldc(self):
        self.eval_cldc_loop()
        self.error_events(self.rule_report)