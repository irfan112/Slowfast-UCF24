import os
import torch
import numpy as np
import csv
from torchvision import transforms

from . import utils as utils
from .build import DATASET_REGISTRY

@DATASET_REGISTRY.register()
class Ucf24(torch.utils.data.Dataset):
    """
    UCF24 Dataset for action detection
    """
    
    def __init__(self, cfg, mode, num_retries=10):
        """
        Args:
            cfg (CfgNode): configs.
            mode (string): Options includes `train`, `val`, or `test`.
            num_retries (int): number of retries for reading frames.
        """
        self.mode = mode
        self.cfg = cfg
        
        self._video_meta = {}
        self._num_retries = num_retries
        
        # Load CSV
        if mode == "train":
            csv_file = os.path.join(
                cfg.DATA.PATH_TO_DATA_DIR, 
                cfg.DATA.TRAIN_CSV
            )
        elif mode == "val" or mode == "test":
            csv_file = os.path.join(
                cfg.DATA.PATH_TO_DATA_DIR,
                cfg.DATA.TEST_CSV
            )
        
        self._load_data(csv_file)
        
    def _load_data(self, csv_file):
        """Load data from CSV"""
        self._samples = []
        
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self._samples.append({
                    'path': row['path'],
                    'label': int(row['labels']),
                    'bbox': [
                        float(row['x1']),
                        float(row['y1']),
                        float(row['x2']),
                        float(row['y2'])
                    ],
                    'video_id': row['original_video_id'],
                    'frame_id': int(row['frame_id'])
                })
        
        print(f"Loaded {len(self._samples)} samples for {self.mode} mode")
    
    def __len__(self):
        return len(self._samples)
    
    def __getitem__(self, index):
        """
        Returns:
            frames (tensor): frames of shape (C, T, H, W).
            label (int): class label.
            index (int): sample index.
        """
        sample = self._samples[index]
        
        # For UCF24, we need to load temporal context around this frame
        # This is simplified - you'd need to implement proper temporal sampling
        
        # Load single frame (you should modify this to load multiple frames)
        import cv2
        frame = cv2.imread(sample['path'])
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Crop to bounding box region
        x1, y1, x2, y2 = sample['bbox']
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # Add some padding
        h, w = frame.shape[:2]
        pad = 20
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)
        
        frame = frame[y1:y2, x1:x2]
        
        # Resize to expected size
        frame = cv2.resize(frame, (self.cfg.DATA.TRAIN_CROP_SIZE, 
                                   self.cfg.DATA.TRAIN_CROP_SIZE))
        
        # Convert to tensor
        frame = torch.from_numpy(frame).float()
        frame = frame.permute(2, 0, 1)  # HWC -> CHW
        
        # Normalize
        frame = frame / 255.0
        mean = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1)
        std = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1)
        frame = (frame - mean) / std
        
        # For SlowFast, we need to create slow and fast pathways
        # This is a simplified version - stack same frame for now
        num_frames = self.cfg.DATA.NUM_FRAMES
        frames = frame.unsqueeze(1).repeat(1, num_frames, 1, 1)
        
        label = sample['label']
        
        return frames, label, index