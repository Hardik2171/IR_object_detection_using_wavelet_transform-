"""
Enhanced Infrared Small Object Detection and Tracking System
with Comprehensive Multi-Object Tracking (MOT) Evaluation Metrics

This implementation addresses:
1. False positive reduction in dynamic backgrounds
2. Multi-scale detection for varying target sizes
3. Adaptive background modeling with motion compensation
4. Comprehensive evaluation metrics (MOTA, MOTP, Precision, Recall, F1, IoU)

Reference Papers:
- Bernardin & Stiefelhagen (2008): "Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics"
- Dynamic Background Reconstruction (DBR) for ISTD (2023)
- Region-Adaptive Clutter Rejection for Sea-Based IRST

Author: Research Implementation
Date: 2025
"""

import cv2
import numpy as np
import pywt
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass, field
from collections import deque
import time
import re
from scipy.optimize import linear_sum_assignment


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class Detection:
    """Represents a detected object with comprehensive features"""
    x: int
    y: int
    confidence: float
    frame_id: int
    box: Tuple[int, int, int, int]  # (x, y, w, h)
    area: float
    intensity: float
    scale: int = 0
    scr: float = 0.0  # Signal-to-Clutter Ratio
    local_contrast: float = 0.0
    
    def get_center(self) -> Tuple[int, int]:
        return (self.x, self.y)
    
    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Return bbox as (x1, y1, x2, y2)"""
        return (self.box[0], self.box[1], 
                self.box[0] + self.box[2], self.box[1] + self.box[3])


@dataclass
class GroundTruth:
    """Ground truth annotation for a frame"""
    frame_id: int
    object_id: int
    x: int
    y: int
    bbox: Optional[Tuple[int, int, int, int]] = None  # If available
    
    def get_center(self) -> Tuple[int, int]:
        return (self.x, self.y)


@dataclass
class Track:
    """Represents a tracked object with trajectory history"""
    id: int
    detections: deque
    active: bool = True
    lost_frames: int = 0
    confirmed: bool = False
    confirmation_count: int = 0
    velocity_history: deque = field(default_factory=lambda: deque(maxlen=10))
    matched_gt_id: int = -1  # For ID switch detection
    
    def predict_next(self) -> Tuple[int, int]:
        """Predict next position using velocity estimation"""
        if len(self.detections) < 2:
            last = self.detections[-1]
            return (last.x, last.y)
        
        positions = [(d.x, d.y) for d in list(self.detections)[-7:]]
        if len(positions) < 2:
            return positions[-1]
        
        velocities = [(positions[i+1][0] - positions[i][0], 
                      positions[i+1][1] - positions[i][1]) 
                     for i in range(len(positions)-1)]
        
        weights = [0.5 ** (len(velocities) - 1 - i) for i in range(len(velocities))]
        weight_sum = sum(weights)
        
        avg_vx = sum(v[0] * w for v, w in zip(velocities, weights)) / weight_sum
        avg_vy = sum(v[1] * w for v, w in zip(velocities, weights)) / weight_sum
        
        last = self.detections[-1]
        return (int(last.x + avg_vx), int(last.y + avg_vy))
    
    def get_velocity_consistency(self) -> float:
        """Measure velocity consistency for trajectory validation"""
        if len(self.detections) < 3:
            return 0.0
        
        positions = [(d.x, d.y) for d in list(self.detections)[-6:]]
        if len(positions) < 3:
            return 0.0
        
        velocities = [(positions[i+1][0] - positions[i][0], 
                      positions[i+1][1] - positions[i][1]) 
                     for i in range(len(positions)-1)]
        
        vx_vals = [v[0] for v in velocities]
        vy_vals = [v[1] for v in velocities]
        
        vx_std = np.std(vx_vals) if len(vx_vals) > 1 else 0
        vy_std = np.std(vy_vals) if len(vy_vals) > 1 else 0
        
        max_acceptable_std = 5.0
        consistency = 1.0 - min((vx_std + vy_std) / (2 * max_acceptable_std), 1.0)
        
        return consistency
    
    def get_average_speed(self) -> float:
        """Calculate average speed of the track"""
        if len(self.detections) < 2:
            return 0.0
        
        positions = [(d.x, d.y) for d in self.detections]
        speeds = [np.sqrt((positions[i+1][0] - positions[i][0])**2 + 
                         (positions[i+1][1] - positions[i][1])**2)
                 for i in range(len(positions)-1)]
        
        return np.mean(speeds) if speeds else 0.0


# =============================================================================
# MOT EVALUATION METRICS
# =============================================================================

class MOTMetrics:
    """
    Comprehensive Multi-Object Tracking Evaluation Metrics
    
    Implements CLEAR MOT metrics as defined in:
    Bernardin, K. & Stiefelhagen, R. (2008). "Evaluating Multiple Object 
    Tracking Performance: The CLEAR MOT Metrics"
    
    Metrics computed:
    - MOTA (Multiple Object Tracking Accuracy)
    - MOTP (Multiple Object Tracking Precision)
    - Precision, Recall, F1-Score
    - IoU (Intersection over Union)
    - ID Switches, Fragmentations
    """
    
    def __init__(self, distance_threshold: float = 20.0, iou_threshold: float = 0.3):
        """
        Args:
            distance_threshold: Maximum distance for centroid matching (pixels)
            iou_threshold: Minimum IoU for bbox matching (if available)
        """
        self.distance_threshold = distance_threshold
        self.iou_threshold = iou_threshold
        
        # Per-frame accumulators
        self.frame_metrics = []
        
        # Global accumulators
        self.total_gt = 0
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        self.total_id_switches = 0
        self.total_fragmentations = 0
        self.total_distance = 0.0
        self.total_matches = 0
        
        # Track-to-GT mapping history (for ID switch detection)
        self.track_gt_mapping: Dict[int, int] = {}
        self.gt_track_mapping: Dict[int, int] = {}
        
        # Per-object tracking
        self.gt_tracked_frames: Dict[int, int] = {}
        self.gt_total_frames: Dict[int, int] = {}
        
    def reset(self):
        """Reset all accumulators"""
        self.frame_metrics = []
        self.total_gt = 0
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        self.total_id_switches = 0
        self.total_fragmentations = 0
        self.total_distance = 0.0
        self.total_matches = 0
        self.track_gt_mapping = {}
        self.gt_track_mapping = {}
        self.gt_tracked_frames = {}
        self.gt_total_frames = {}
    
    def compute_distance(self, det: Detection, gt: GroundTruth) -> float:
        """Compute Euclidean distance between detection and ground truth"""
        return np.sqrt((det.x - gt.x)**2 + (det.y - gt.y)**2)
    
    def compute_iou(self, bbox1: Tuple[int, int, int, int], 
                    bbox2: Tuple[int, int, int, int]) -> float:
        """
        Compute Intersection over Union between two bounding boxes
        
        Args:
            bbox1, bbox2: Bounding boxes as (x1, y1, x2, y2)
        
        Returns:
            IoU value between 0 and 1
        """
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        union = area1 + area2 - intersection
        
        if union <= 0:
            return 0.0
        
        return intersection / union
    
    def update(self, frame_id: int, detections: List[Detection], 
               ground_truths: List[GroundTruth]) -> Dict:
        """
        Update metrics with detections and ground truths for a single frame
        
        Uses Hungarian algorithm for optimal matching
        
        Returns:
            Dictionary with frame-level metrics
        """
        n_det = len(detections)
        n_gt = len(ground_truths)
        
        if n_gt == 0 and n_det == 0:
            return {'tp': 0, 'fp': 0, 'fn': 0, 'id_switches': 0}
        
        # Build cost matrix
        if n_det > 0 and n_gt > 0:
            cost_matrix = np.zeros((n_det, n_gt))
            
            for i, det in enumerate(detections):
                for j, gt in enumerate(ground_truths):
                    dist = self.compute_distance(det, gt)
                    cost_matrix[i, j] = dist if dist <= self.distance_threshold else 1e6
            
            # Hungarian algorithm for optimal assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            # Process matches
            tp = 0
            fp = 0
            id_switches = 0
            matched_gt = set()
            matched_det = set()
            frame_distances = []
            
            for det_idx, gt_idx in zip(row_ind, col_ind):
                if cost_matrix[det_idx, gt_idx] <= self.distance_threshold:
                    det = detections[det_idx]
                    gt = ground_truths[gt_idx]
                    
                    # Check for ID switch
                    track_id = getattr(det, 'track_id', det_idx)
                    gt_id = gt.object_id
                    
                    if track_id in self.track_gt_mapping:
                        if self.track_gt_mapping[track_id] != gt_id:
                            id_switches += 1
                    
                    self.track_gt_mapping[track_id] = gt_id
                    self.gt_track_mapping[gt_id] = track_id
                    
                    tp += 1
                    matched_gt.add(gt_idx)
                    matched_det.add(det_idx)
                    frame_distances.append(cost_matrix[det_idx, gt_idx])
                    
                    # Update per-object tracking
                    if gt_id not in self.gt_tracked_frames:
                        self.gt_tracked_frames[gt_id] = 0
                    self.gt_tracked_frames[gt_id] += 1
            
            # False positives: unmatched detections
            fp = n_det - len(matched_det)
            
            # False negatives: unmatched ground truths
            fn = n_gt - len(matched_gt)
            
        else:
            tp = 0
            fp = n_det
            fn = n_gt
            id_switches = 0
            frame_distances = []
        
        # Update per-object total frames
        for gt in ground_truths:
            if gt.object_id not in self.gt_total_frames:
                self.gt_total_frames[gt.object_id] = 0
            self.gt_total_frames[gt.object_id] += 1
        
        # Update global accumulators
        self.total_gt += n_gt
        self.total_tp += tp
        self.total_fp += fp
        self.total_fn += fn
        self.total_id_switches += id_switches
        
        if frame_distances:
            self.total_distance += sum(frame_distances)
            self.total_matches += len(frame_distances)
        
        frame_metric = {
            'frame_id': frame_id,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'n_gt': n_gt,
            'n_det': n_det,
            'id_switches': id_switches,
            'distances': frame_distances
        }
        self.frame_metrics.append(frame_metric)
        
        return frame_metric
    
    def compute_mota(self) -> float:
        """
        Compute Multiple Object Tracking Accuracy (MOTA)
        
        MOTA = 1 - (FN + FP + IDSW) / GT
        
        Range: (-inf, 1], where 1 is perfect tracking
        """
        if self.total_gt == 0:
            return 0.0
        
        errors = self.total_fn + self.total_fp + self.total_id_switches
        mota = 1.0 - (errors / self.total_gt)
        
        return mota
    
    def compute_motp(self) -> float:
        """
        Compute Multiple Object Tracking Precision (MOTP)
        
        MOTP = sum(distances) / num_matches
        
        Lower is better (average localization error)
        """
        if self.total_matches == 0:
            return 0.0
        
        return self.total_distance / self.total_matches
    
    def compute_precision(self) -> float:
        """
        Compute Precision = TP / (TP + FP)
        
        Measures how many detected objects are actually true targets
        """
        total_positives = self.total_tp + self.total_fp
        if total_positives == 0:
            return 0.0
        
        return self.total_tp / total_positives
    
    def compute_recall(self) -> float:
        """
        Compute Recall = TP / (TP + FN)
        
        Measures how many true targets were detected
        """
        total_actual = self.total_tp + self.total_fn
        if total_actual == 0:
            return 0.0
        
        return self.total_tp / total_actual
    
    def compute_f1_score(self) -> float:
        """
        Compute F1 Score = 2 * (Precision * Recall) / (Precision + Recall)
        
        Harmonic mean of precision and recall
        """
        precision = self.compute_precision()
        recall = self.compute_recall()
        
        if precision + recall == 0:
            return 0.0
        
        return 2.0 * (precision * recall) / (precision + recall)
    
    def compute_mostly_tracked(self, threshold: float = 0.8) -> float:
        """
        Compute percentage of Mostly Tracked (MT) objects
        
        An object is MT if tracked for >= threshold of its lifespan
        """
        if not self.gt_total_frames:
            return 0.0
        
        mt_count = 0
        for gt_id, total in self.gt_total_frames.items():
            tracked = self.gt_tracked_frames.get(gt_id, 0)
            if total > 0 and (tracked / total) >= threshold:
                mt_count += 1
        
        return mt_count / len(self.gt_total_frames)
    
    def compute_mostly_lost(self, threshold: float = 0.2) -> float:
        """
        Compute percentage of Mostly Lost (ML) objects
        
        An object is ML if tracked for <= threshold of its lifespan
        """
        if not self.gt_total_frames:
            return 0.0
        
        ml_count = 0
        for gt_id, total in self.gt_total_frames.items():
            tracked = self.gt_tracked_frames.get(gt_id, 0)
            if total > 0 and (tracked / total) <= threshold:
                ml_count += 1
        
        return ml_count / len(self.gt_total_frames)
    
    def get_summary(self) -> Dict:
        """
        Get comprehensive summary of all metrics
        
        Returns:
            Dictionary containing all computed metrics
        """
        return {
            # Primary MOT metrics
            'MOTA': self.compute_mota(),
            'MOTP': self.compute_motp(),
            
            # Detection metrics
            'Precision': self.compute_precision(),
            'Recall': self.compute_recall(),
            'F1': self.compute_f1_score(),
            
            # Track quality metrics
            'MT': self.compute_mostly_tracked(),
            'ML': self.compute_mostly_lost(),
            
            # Raw counts
            'TP': self.total_tp,
            'FP': self.total_fp,
            'FN': self.total_fn,
            'ID_Switches': self.total_id_switches,
            'Total_GT': self.total_gt,
            'Total_Matches': self.total_matches,
            
            # Derived metrics
            'FP_Rate': self.total_fp / max(1, self.total_gt),
            'FN_Rate': self.total_fn / max(1, self.total_gt),
        }
    
    def print_summary(self):
        """Print formatted summary of metrics"""
        summary = self.get_summary()
        
        print("\n" + "="*70)
        print("MULTI-OBJECT TRACKING EVALUATION METRICS")
        print("="*70)
        
        print("\n[Primary MOT Metrics]")
        print(f"  MOTA (Multiple Object Tracking Accuracy): {summary['MOTA']:.4f}")
        print(f"  MOTP (Multiple Object Tracking Precision): {summary['MOTP']:.2f} pixels")
        
        print("\n[Detection Performance]")
        print(f"  Precision: {summary['Precision']:.4f}")
        print(f"  Recall:    {summary['Recall']:.4f}")
        print(f"  F1 Score:  {summary['F1']:.4f}")
        
        print("\n[Track Quality]")
        print(f"  Mostly Tracked (MT): {summary['MT']*100:.1f}%")
        print(f"  Mostly Lost (ML):    {summary['ML']*100:.1f}%")
        
        print("\n[Raw Statistics]")
        print(f"  True Positives:  {summary['TP']}")
        print(f"  False Positives: {summary['FP']}")
        print(f"  False Negatives: {summary['FN']}")
        print(f"  ID Switches:     {summary['ID_Switches']}")
        print(f"  Total GT:        {summary['Total_GT']}")
        
        print("\n[Error Rates]")
        print(f"  False Positive Rate: {summary['FP_Rate']:.4f}")
        print(f"  False Negative Rate: {summary['FN_Rate']:.4f}")
        
        print("="*70 + "\n")


# =============================================================================
# BACKGROUND MOTION ANALYSIS
# =============================================================================

class BackgroundMotionAnalyzer:
    """
    Analyzes background motion to distinguish dynamic from static backgrounds
    
    Key indicators:
    - Global motion estimation (camera/platform movement)
    - Local motion variance (clutter, clouds, waves)
    - Edge density changes over time
    """
    
    def __init__(self, history_length: int = 10):
        self.history_length = history_length
        self.frame_history = deque(maxlen=history_length)
        self.motion_history = deque(maxlen=history_length)
        
    def analyze(self, frame: np.ndarray) -> Dict:
        """
        Analyze frame for background motion characteristics
        
        Returns:
            Dictionary with motion analysis results
        """
        self.frame_history.append(frame.copy())
        
        if len(self.frame_history) < 2:
            return {
                'is_dynamic': False,
                'global_motion': 0.0,
                'local_variance': 0.0,
                'edge_change': 0.0,
                'motion_type': 'unknown'
            }
        
        prev_frame = self.frame_history[-2]
        curr_frame = self.frame_history[-1]
        
        # Global motion estimation using optical flow
        global_motion = self._estimate_global_motion(prev_frame, curr_frame)
        
        # Local motion variance
        local_variance = self._compute_local_variance(prev_frame, curr_frame)
        
        # Edge density change
        edge_change = self._compute_edge_change(prev_frame, curr_frame)
        
        # Classify motion type
        motion_magnitude = np.sqrt(global_motion[0]**2 + global_motion[1]**2)
        
        motion_info = {
            'global_motion_x': global_motion[0],
            'global_motion_y': global_motion[1],
            'global_motion_magnitude': motion_magnitude,
            'local_variance': local_variance,
            'edge_change': edge_change,
        }
        
        self.motion_history.append(motion_info)
        
        # Determine if background is dynamic
        avg_local_var = np.mean([m['local_variance'] for m in self.motion_history])
        avg_edge_change = np.mean([m['edge_change'] for m in self.motion_history])
        
        is_dynamic = avg_local_var > 50 or avg_edge_change > 0.1
        
        motion_type = 'static'
        if motion_magnitude > 2:
            motion_type = 'camera_motion'
        elif avg_local_var > 100:
            motion_type = 'clutter'
        elif is_dynamic:
            motion_type = 'dynamic'
        
        return {
            'is_dynamic': is_dynamic,
            'global_motion': motion_magnitude,
            'local_variance': avg_local_var,
            'edge_change': avg_edge_change,
            'motion_type': motion_type
        }
    
    def _estimate_global_motion(self, prev: np.ndarray, curr: np.ndarray) -> Tuple[float, float]:
        """Estimate global camera motion using phase correlation"""
        # Use phase correlation for translation estimation
        f1 = np.fft.fft2(prev.astype(np.float32))
        f2 = np.fft.fft2(curr.astype(np.float32))
        
        cross_power = (f1 * np.conj(f2)) / (np.abs(f1 * np.conj(f2)) + 1e-10)
        shift = np.fft.ifft2(cross_power)
        shift = np.abs(shift)
        
        max_idx = np.unravel_index(np.argmax(shift), shift.shape)
        
        dy = max_idx[0] if max_idx[0] < prev.shape[0] // 2 else max_idx[0] - prev.shape[0]
        dx = max_idx[1] if max_idx[1] < prev.shape[1] // 2 else max_idx[1] - prev.shape[1]
        
        return (float(dx), float(dy))
    
    def _compute_local_variance(self, prev: np.ndarray, curr: np.ndarray) -> float:
        """Compute local motion variance using frame differencing"""
        diff = cv2.absdiff(prev, curr)
        
        # Compute variance of the difference
        local_var = np.var(diff)
        
        return float(local_var)
    
    def _compute_edge_change(self, prev: np.ndarray, curr: np.ndarray) -> float:
        """Compute change in edge density between frames"""
        edges_prev = cv2.Canny(prev, 50, 150)
        edges_curr = cv2.Canny(curr, 50, 150)
        
        density_prev = np.sum(edges_prev > 0) / edges_prev.size
        density_curr = np.sum(edges_curr > 0) / edges_curr.size
        
        return abs(density_curr - density_prev)


# =============================================================================
# MULTI-SCALE DETECTION
# =============================================================================

class MultiScaleDetector:
    """
    Multi-scale detector for handling targets of varying sizes
    
    Addresses the challenge of detecting both small (point-like) targets
    and larger targets that may appear in different sequences
    """
    
    def __init__(self, scales: List[float] = [0.5, 1.0, 2.0],
                 min_area_base: int = 4, max_area_base: int = 400,
                 min_scr: float = 2.0, min_contrast: float = 0.1):
        self.scales = scales
        self.min_area_base = min_area_base
        self.max_area_base = max_area_base
        self.min_scr = min_scr
        self.min_contrast = min_contrast
        
    def detect(self, fg_image: np.ndarray, original: np.ndarray,
               frame_id: int, motion_info: Dict = None) -> List[Detection]:
        """
        Perform multi-scale detection
        
        Args:
            fg_image: Foreground/enhanced image
            original: Original frame for feature computation
            frame_id: Current frame number
            motion_info: Background motion analysis results
        
        Returns:
            List of Detection objects
        """
        all_detections = []
        
        for scale in self.scales:
            # Adjust area thresholds for each scale
            min_area = int(self.min_area_base * scale)
            max_area = int(self.max_area_base * scale)
            
            # Adjust SCR threshold based on background dynamics
            scr_threshold = self.min_scr
            if motion_info and motion_info.get('is_dynamic', False):
                scr_threshold = self.min_scr * 1.5  # Stricter for dynamic backgrounds
            
            # Scale the image if needed
            if scale != 1.0:
                h, w = fg_image.shape
                new_size = (int(w * scale), int(h * scale))
                fg_scaled = cv2.resize(fg_image, new_size, interpolation=cv2.INTER_LINEAR)
                orig_scaled = cv2.resize(original, new_size, interpolation=cv2.INTER_LINEAR)
            else:
                fg_scaled = fg_image
                orig_scaled = original
            
            # Detect at this scale
            detections = self._detect_single_scale(
                fg_scaled, orig_scaled, frame_id,
                min_area, max_area, scr_threshold, scale
            )
            
            # Transform detections back to original scale
            if scale != 1.0:
                for det in detections:
                    det.x = int(det.x / scale)
                    det.y = int(det.y / scale)
                    det.box = (int(det.box[0] / scale), int(det.box[1] / scale),
                              int(det.box[2] / scale), int(det.box[3] / scale))
            
            all_detections.extend(detections)
        
        # Non-maximum suppression across scales
        all_detections = self._nms(all_detections)
        
        return all_detections
    
    def _detect_single_scale(self, fg_image: np.ndarray, original: np.ndarray,
                             frame_id: int, min_area: int, max_area: int,
                             scr_threshold: float, scale: float) -> List[Detection]:
        """Detect objects at a single scale"""
        detections = []
        
        # Adaptive thresholding
        mean_val = np.mean(fg_image)
        std_val = np.std(fg_image)
        threshold = max(mean_val + 3.5 * std_val, 25)
        
        _, binary = cv2.threshold(fg_image, threshold, 255, cv2.THRESH_BINARY)
        binary = binary.astype(np.uint8)
        
        # Morphological cleaning
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if not (min_area <= area <= max_area):
                continue
            
            M = cv2.moments(contour)
            if M['m00'] == 0:
                continue
            
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            x, y, w, h = cv2.boundingRect(contour)
            
            # Aspect ratio check
            aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
            if aspect_ratio > 4:
                continue
            
            # Compute SCR
            scr = self._compute_scr(original, cx, cy)
            if scr < scr_threshold:
                continue
            
            # Compute local contrast
            contrast = self._compute_local_contrast(original, cx, cy)
            if contrast < self.min_contrast:
                continue
            
            # Get intensity
            roi = fg_image[y:y+h, x:x+w]
            if roi.size == 0:
                continue
            intensity = np.max(roi)
            
            # Compute confidence
            scr_score = min(scr / 5.0, 1.0)
            contrast_score = min(contrast / 0.5, 1.0)
            area_score = 1.0 - abs(area - 50) / 350
            area_score = max(0, area_score)
            
            confidence = 0.4 * scr_score + 0.4 * contrast_score + 0.2 * area_score
            
            detections.append(Detection(
                x=cx, y=cy,
                confidence=confidence,
                frame_id=frame_id,
                box=(x, y, w, h),
                area=area,
                intensity=intensity,
                scale=int(scale * 100),
                scr=scr,
                local_contrast=contrast
            ))
        
        return detections
    
    def _compute_scr(self, image: np.ndarray, x: int, y: int, 
                     inner_r: int = 3, outer_r: int = 15) -> float:
        """Compute Signal-to-Clutter Ratio"""
        h, w = image.shape
        
        x = max(outer_r, min(w - outer_r - 1, x))
        y = max(outer_r, min(h - outer_r - 1, y))
        
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - x)**2 + (Y - y)**2)
        
        inner_mask = dist <= inner_r
        outer_mask = (dist > inner_r) & (dist <= outer_r)
        
        target_pixels = image[inner_mask]
        bg_pixels = image[outer_mask]
        
        if len(target_pixels) == 0 or len(bg_pixels) == 0:
            return 0.0
        
        target_mean = np.mean(target_pixels)
        bg_mean = np.mean(bg_pixels)
        bg_std = np.std(bg_pixels)
        
        if bg_std < 1e-6:
            return 0.0
        
        return abs(target_mean - bg_mean) / bg_std
    
    def _compute_local_contrast(self, image: np.ndarray, x: int, y: int) -> float:
        """Compute local Weber contrast"""
        h, w = image.shape
        
        # Target region
        x1 = max(0, x - 1)
        x2 = min(w, x + 2)
        y1 = max(0, y - 1)
        y2 = min(h, y + 2)
        
        target_intensity = np.max(image[y1:y2, x1:x2])
        
        # Background region
        bg_x1 = max(0, x - 10)
        bg_x2 = min(w, x + 11)
        bg_y1 = max(0, y - 10)
        bg_y2 = min(h, y + 11)
        
        bg_region = image[bg_y1:bg_y2, bg_x1:bg_x2].copy().astype(np.float64)
        
        # Mask center
        cx = x - bg_x1
        cy = y - bg_y1
        mask_x1 = max(0, cx - 2)
        mask_x2 = min(bg_region.shape[1], cx + 3)
        mask_y1 = max(0, cy - 2)
        mask_y2 = min(bg_region.shape[0], cy + 3)
        
        bg_region[mask_y1:mask_y2, mask_x1:mask_x2] = np.nan
        bg_mean = np.nanmean(bg_region)
        
        if bg_mean < 1e-6:
            return 0.0
        
        return max(0, (target_intensity - bg_mean) / bg_mean)
    
    def _nms(self, detections: List[Detection], dist_threshold: float = 10) -> List[Detection]:
        """Non-maximum suppression to remove duplicate detections"""
        if not detections:
            return []
        
        # Sort by confidence
        detections = sorted(detections, key=lambda x: x.confidence, reverse=True)
        
        keep = []
        for det in detections:
            is_duplicate = False
            for kept in keep:
                dist = np.sqrt((det.x - kept.x)**2 + (det.y - kept.y)**2)
                if dist < dist_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                keep.append(det)
        
        return keep


# =============================================================================
# ADAPTIVE BACKGROUND MODEL
# =============================================================================

class AdaptiveBackgroundModel:
    """
    Adaptive background model that adjusts learning rate based on scene dynamics
    
    Key features:
    - Slower adaptation when targets are present
    - Faster adaptation for dynamic backgrounds (clouds, waves)
    - Motion-compensated update for camera movement
    """
    
    def __init__(self, base_learning_rate: float = 0.002):
        self.base_lr = base_learning_rate
        self.bg_model = None
        self.bg_variance = None
        self.frame_count = 0
        self.min_frames = 10
        
    def update(self, frame: np.ndarray, mask: np.ndarray = None,
               motion_info: Dict = None):
        """
        Update background model with adaptive learning rate
        
        Args:
            frame: Current frame
            mask: Optional mask (non-zero = foreground/targets)
            motion_info: Background motion analysis results
        """
        frame_float = frame.astype(np.float32)
        
        if self.bg_model is None:
            self.bg_model = frame_float.copy()
            self.bg_variance = np.ones_like(frame_float) * 100
            self.frame_count = 1
            return
        
        self.frame_count += 1
        
        # Adaptive learning rate based on scene dynamics
        lr = self.base_lr
        
        if motion_info:
            if motion_info.get('motion_type') == 'camera_motion':
                lr = self.base_lr * 2  # Faster adaptation for camera motion
            elif motion_info.get('is_dynamic', False):
                lr = self.base_lr * 1.5  # Moderate increase for dynamic scenes
        
        # Apply mask to avoid adapting to targets
        if mask is not None:
            bg_mask = (mask == 0).astype(np.float32)
            alpha = lr * bg_mask
        else:
            alpha = lr
        
        # Update model
        self.bg_model = (1 - alpha) * self.bg_model + alpha * frame_float
        
        # Update variance
        diff_sq = (frame_float - self.bg_model) ** 2
        self.bg_variance = (1 - alpha) * self.bg_variance + alpha * diff_sq
    
    def subtract(self, frame: np.ndarray) -> np.ndarray:
        """Subtract background and return foreground"""
        if self.bg_model is None:
            return np.zeros_like(frame)
        
        frame_float = frame.astype(np.float32)
        diff = np.abs(frame_float - self.bg_model)
        
        # Adaptive threshold
        std = np.sqrt(self.bg_variance + 1e-6)
        threshold = 3.0 * std + 5
        
        fg = np.where(diff > threshold, diff, 0)
        
        if fg.max() > 0:
            fg = (fg / fg.max() * 255)
        
        return fg.astype(np.uint8)
    
    def is_ready(self) -> bool:
        return self.frame_count >= self.min_frames


# =============================================================================
# LABEL LOADER
# =============================================================================

class LabelLoader:
    """Load ground truth labels from various formats"""
    
    def __init__(self, label_path: str):
        self.labels: Dict[int, List[GroundTruth]] = {}
        self.load_labels(label_path)
    
    def load_labels(self, label_path: str):
        """Parse label file"""
        path = Path(label_path)
        if not path.exists():
            print(f"Warning: Label file not found: {label_path}")
            return
        
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # Parse format: frame:N num_objects object:id x y
                match = re.match(r'frame:(\d+)\s+(\d+)\s+object:(\d+)\s+(\d+)\s+(\d+)', line)
                if match:
                    frame_id = int(match.group(1))
                    obj_id = int(match.group(3))
                    x = int(match.group(4))
                    y = int(match.group(5))
                    
                    gt = GroundTruth(frame_id=frame_id, object_id=obj_id, x=x, y=y)
                    
                    if frame_id not in self.labels:
                        self.labels[frame_id] = []
                    self.labels[frame_id].append(gt)
    
    def get_ground_truths(self, frame_id: int) -> List[GroundTruth]:
        """Get ground truth objects for a frame"""
        return self.labels.get(frame_id, [])


# =============================================================================
# TRACKER
# =============================================================================

class EnhancedTracker:
    """Enhanced tracker with trajectory validation"""
    
    def __init__(self, max_lost_frames: int = 10, distance_threshold: float = 30,
                 confirmation_frames: int = 5):
        self.tracks: List[Track] = []
        self.next_track_id = 0
        self.max_lost_frames = max_lost_frames
        self.distance_threshold = distance_threshold
        self.confirmation_frames = confirmation_frames
        
    def update(self, detections: List[Detection], frame_id: int):
        """Update tracks with new detections"""
        for det in detections:
            det.frame_id = frame_id
        
        # Predict positions
        predictions = {}
        for track in self.tracks:
            if track.active:
                predictions[track.id] = track.predict_next()
        
        # Associate
        matched_pairs = self._associate(detections, predictions)
        
        matched_tracks = set()
        matched_dets = set()
        
        for det_idx, track_id in matched_pairs:
            det = detections[det_idx]
            for track in self.tracks:
                if track.id == track_id:
                    det.track_id = track_id  # Add track ID to detection for metrics
                    track.detections.append(det)
                    track.lost_frames = 0
                    track.confirmation_count += 1
                    
                    if not track.confirmed:
                        if track.confirmation_count >= self.confirmation_frames:
                            if self._validate_trajectory(track):
                                track.confirmed = True
                    
                    matched_tracks.add(track_id)
                    matched_dets.add(det_idx)
                    break
        
        # Create new tracks
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_dets and det.confidence > 0.5:
                new_track = Track(
                    id=self.next_track_id,
                    detections=deque([det], maxlen=100),
                    confirmation_count=1
                )
                det.track_id = self.next_track_id
                self.tracks.append(new_track)
                self.next_track_id += 1
        
        # Update lost tracks
        for track in self.tracks:
            if track.id not in matched_tracks and track.active:
                track.lost_frames += 1
                if track.lost_frames > self.max_lost_frames:
                    track.active = False
    
    def _associate(self, detections: List[Detection],
                   predictions: Dict[int, Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Associate detections to tracks using Hungarian algorithm"""
        if not detections or not predictions:
            return []
        
        track_ids = list(predictions.keys())
        
        cost_matrix = np.zeros((len(detections), len(track_ids)))
        
        for i, det in enumerate(detections):
            for j, track_id in enumerate(track_ids):
                pred_x, pred_y = predictions[track_id]
                dist = np.sqrt((det.x - pred_x)**2 + (det.y - pred_y)**2)
                cost_matrix[i, j] = dist
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched_pairs = []
        for det_idx, track_idx in zip(row_ind, col_ind):
            if cost_matrix[det_idx, track_idx] < self.distance_threshold:
                matched_pairs.append((det_idx, track_ids[track_idx]))
        
        return matched_pairs
    
    def _validate_trajectory(self, track: Track) -> bool:
        """Validate track based on trajectory characteristics"""
        if len(track.detections) < 5:
            return False
        
        consistency = track.get_velocity_consistency()
        if consistency < 0.4:
            return False
        
        avg_speed = track.get_average_speed()
        if not (0.3 <= avg_speed <= 25):
            return False
        
        return True
    
    def get_confirmed_tracks(self, min_length: int = 5) -> List[Track]:
        """Return confirmed tracks"""
        return [t for t in self.tracks
                if t.active and t.confirmed and len(t.detections) >= min_length]
    
    def get_all_active_tracks(self) -> List[Track]:
        """Return all active tracks"""
        return [t for t in self.tracks if t.active]


# =============================================================================
# WAVELET PREPROCESSOR
# =============================================================================

class WaveletPreprocessor:
    """Wavelet-based denoising preprocessor"""
    
    def __init__(self, wavelet: str = 'db4', levels: int = 3):
        self.wavelet = wavelet
        self.levels = levels
        
    def denoise(self, frame: np.ndarray, threshold_scale: float = 3.0) -> np.ndarray:
        """Apply wavelet denoising"""
        coeffs = pywt.wavedec2(frame, self.wavelet, level=self.levels)
        
        denoised_coeffs = [coeffs[0]]
        
        for detail_tuple in coeffs[1:]:
            denoised_details = []
            for d in detail_tuple:
                sigma = np.median(np.abs(d)) / 0.6745
                var_signal = max(np.var(d) - sigma**2, 0)
                
                if var_signal > 0:
                    threshold = sigma**2 / np.sqrt(var_signal)
                else:
                    threshold = np.max(np.abs(d))
                
                threshold = min(threshold * threshold_scale, np.max(np.abs(d)) * 0.8)
                denoised = pywt.threshold(d, threshold, mode='soft')
                denoised_details.append(denoised)
            
            denoised_coeffs.append(tuple(denoised_details))
        
        denoised = pywt.waverec2(denoised_coeffs, self.wavelet)
        
        if denoised.shape != frame.shape:
            denoised = denoised[:frame.shape[0], :frame.shape[1]]
        
        return np.clip(denoised, 0, 255).astype(np.uint8)


# =============================================================================
# MAIN DETECTION SYSTEM
# =============================================================================

class EnhancedIRDetectionSystem:
    """
    Complete IR Detection and Tracking System with Evaluation
    """
    
    def __init__(self, dataset_path: str, label_path: str = None):
        self.dataset_path = Path(dataset_path)
        self.label_path = label_path
        self.labels = None
        
        # Components
        self.wavelet_processor = WaveletPreprocessor(wavelet='db4', levels=3)
        self.bg_model = AdaptiveBackgroundModel(base_learning_rate=0.002)
        self.motion_analyzer = BackgroundMotionAnalyzer(history_length=10)
        self.detector = MultiScaleDetector(
            scales=[0.75, 1.0, 1.5],
            min_area_base=4,
            max_area_base=400,
            min_scr=2.0,
            min_contrast=0.1
        )
        self.tracker = EnhancedTracker(
            max_lost_frames=12,
            distance_threshold=35,
            confirmation_frames=5
        )
        
        # Evaluation
        self.mot_metrics = MOTMetrics(distance_threshold=20.0)
        
        # Statistics
        self.processing_times = []
        self.frame_count = 0
        
    def load_sequence(self, seq_name: str) -> List[np.ndarray]:
        """Load image sequence"""
        seq_path = self.dataset_path / seq_name
        
        if not seq_path.exists():
            raise ValueError(f"Sequence not found: {seq_path}")
        
        image_files = sorted(seq_path.glob("*.bmp"),
                            key=lambda x: int(x.stem) if x.stem.isdigit() else 0)
        
        if not image_files:
            raise ValueError(f"No .bmp files in {seq_path}")
        
        frames = []
        for img_file in image_files:
            frame = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if frame is not None:
                frames.append(frame)
        
        return frames
    
    def load_labels(self, seq_num: int):
        """Load ground truth labels"""
        if self.label_path:
            label_file = Path(self.label_path) / f"data{seq_num}.txt"
            if label_file.exists():
                self.labels = LabelLoader(str(label_file))
                print(f"Loaded labels from {label_file}")
            else:
                print(f"Label file not found: {label_file}")
                self.labels = None
    
    def process_frame(self, frame: np.ndarray, frame_id: int) -> Tuple[np.ndarray, List[Track], Dict]:
        """Process single frame"""
        start_time = time.time()
        
        # Analyze background motion
        motion_info = self.motion_analyzer.analyze(frame)
        
        # Wavelet denoising
        denoised = self.wavelet_processor.denoise(frame)
        
        # Background subtraction
        fg = self.bg_model.subtract(denoised)
        self.bg_model.update(denoised, motion_info=motion_info)
        
        # Detection
        detections = []
        if self.bg_model.is_ready():
            detections = self.detector.detect(fg, denoised, frame_id, motion_info)
        
        # Tracking
        self.tracker.update(detections, frame_id)
        confirmed_tracks = self.tracker.get_confirmed_tracks(min_length=5)
        
        # Evaluate against ground truth
        if self.labels:
            gt_list = self.labels.get_ground_truths(frame_id)
            
            # Create detection list from confirmed tracks
            track_detections = []
            for track in confirmed_tracks:
                if track.detections:
                    last_det = track.detections[-1]
                    last_det.track_id = track.id
                    track_detections.append(last_det)
            
            self.mot_metrics.update(frame_id, track_detections, gt_list)
        
        # Visualization
        vis_frame = self._visualize(frame, confirmed_tracks, fg, denoised, frame_id, motion_info)
        
        self.processing_times.append(time.time() - start_time)
        self.frame_count += 1
        
        debug_info = {
            'raw_detections': len(detections),
            'confirmed_tracks': len(confirmed_tracks),
            'motion_type': motion_info.get('motion_type', 'unknown'),
            'is_dynamic': motion_info.get('is_dynamic', False)
        }
        
        return vis_frame, confirmed_tracks, debug_info
    
    def _visualize(self, frame: np.ndarray, tracks: List[Track],
                   fg: np.ndarray, denoised: np.ndarray,
                   frame_id: int, motion_info: Dict) -> np.ndarray:
        """Create visualization"""
        vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        
        # Draw ground truth
        if self.labels:
            gt_list = self.labels.get_ground_truths(frame_id)
            for gt in gt_list:
                cv2.circle(vis, (gt.x, gt.y), 12, (0, 255, 0), 1)
                cv2.putText(vis, f"GT{gt.object_id}", (gt.x + 15, gt.y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
        
        # Draw tracks
        colors = [(255, 200, 0), (0, 200, 255), (255, 0, 200),
                  (200, 255, 0), (200, 0, 255), (0, 255, 200)]
        
        for track in tracks:
            color = colors[track.id % len(colors)]
            
            points = [(d.x, d.y) for d in track.detections]
            for i in range(len(points) - 1):
                cv2.line(vis, points[i], points[i+1], color, 1)
            
            if track.detections:
                last = track.detections[-1]
                cv2.circle(vis, (last.x, last.y), 8, color, 2)
                cv2.putText(vis, f"T{track.id}", (last.x + 10, last.y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Add info
        cv2.putText(vis, f"Frame: {frame_id}", (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(vis, f"BG: {motion_info.get('motion_type', 'unknown')}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(vis, f"Tracks: {len(tracks)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return vis
    
    def process_sequence(self, seq_name: str, display: bool = True,
                         save_output: bool = False, output_path: str = None):
        """Process entire sequence"""
        print(f"\n{'='*60}")
        print(f"Processing: {seq_name}")
        print(f"{'='*60}")
        
        # Load frames
        frames = self.load_sequence(seq_name)
        print(f"Loaded {len(frames)} frames")
        
        # Load labels
        seq_num = int(''.join(filter(str.isdigit, seq_name))) if any(c.isdigit() for c in seq_name) else 1
        self.load_labels(seq_num)
        
        # Reset metrics
        self.mot_metrics.reset()
        
        output_frames = []
        
        for frame_id, frame in enumerate(frames):
            vis_frame, tracks, debug_info = self.process_frame(frame, frame_id)
            
            if display:
                cv2.imshow('IR Detection', vis_frame)
                key = cv2.waitKey(30) & 0xFF
                if key == ord('q'):
                    break
            
            if save_output:
                output_frames.append(vis_frame)
            
            if (frame_id + 1) % 50 == 0:
                avg_fps = 1.0 / np.mean(self.processing_times[-50:])
                print(f"Progress: {frame_id + 1}/{len(frames)} | FPS: {avg_fps:.1f}")
        
        if display:
            cv2.destroyAllWindows()
        
        # Print metrics
        self._print_statistics()
        self.mot_metrics.print_summary()
        
        if save_output and output_frames and output_path:
            self._save_video(output_frames, output_path)
        
        return self.mot_metrics.get_summary()
    
    def _print_statistics(self):
        """Print processing statistics"""
        print(f"\n{'='*60}")
        print("Processing Statistics:")
        print(f"{'='*60}")
        print(f"Total frames: {self.frame_count}")
        print(f"Average FPS: {1.0 / np.mean(self.processing_times):.2f}")
        print(f"Total tracks: {self.tracker.next_track_id}")
        print(f"Confirmed tracks: {len(self.tracker.get_confirmed_tracks())}")
    
    def _save_video(self, frames: List[np.ndarray], output_path: str):
        """Save output video"""
        if not frames:
            return
        
        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, 30.0, (w, h))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        print(f"Video saved: {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main function"""
    import sys
    
    try:
        import pywt
        print("✓ PyWavelets available")
    except ImportError:
        print("ERROR: PyWavelets not installed")
        print("Install with: pip install PyWavelets")
        sys.exit(1)
    
    try:
        from scipy.optimize import linear_sum_assignment
        print("✓ SciPy available")
    except ImportError:
        print("ERROR: SciPy not installed")
        print("Install with: pip install scipy")
        sys.exit(1)
    
    print("\n" + "="*70)
    print("ENHANCED IR SMALL OBJECT DETECTION SYSTEM")
    print("with Comprehensive MOT Evaluation Metrics")
    print("="*70)
    
    print("\nKey Features:")
    print("  • Multi-scale detection for varying target sizes")
    print("  • Background motion analysis (static vs dynamic)")
    print("  • Adaptive background modeling")
    print("  • CLEAR MOT metrics (MOTA, MOTP)")
    print("  • Precision, Recall, F1-Score")
    print("  • Track quality metrics (MT, ML)")
    
    print("\nControls:")
    print("  • Press 'q' to quit")
    print("="*70 + "\n")
    
    # Configuration
    dataset_path = "IR_dataset"
    label_path = "IR_dataset/data_label"
    
    # Process sequences
    all_results = []
    
    for seq_num in range(1, 23):
        seq_name = f"sequ{seq_num}"
        
        try:
            system = EnhancedIRDetectionSystem(dataset_path, label_path)
            output_path = f"output/output_enhanced_{seq_name}.avi"
            
            results = system.process_sequence(
                seq_name,
                display=True,
                save_output=True,
                output_path=output_path
            )
            
            all_results.append({
                'sequence': seq_name,
                **results
            })
            
        except Exception as e:
            print(f"Skipping {seq_name}: {e}")
    
    # Print aggregate results
    if all_results:
        print("\n" + "="*70)
        print("AGGREGATE RESULTS ACROSS ALL SEQUENCES")
        print("="*70)
        
        avg_mota = np.mean([r['MOTA'] for r in all_results])
        avg_motp = np.mean([r['MOTP'] for r in all_results if r['MOTP'] > 0])
        avg_precision = np.mean([r['Precision'] for r in all_results])
        avg_recall = np.mean([r['Recall'] for r in all_results])
        avg_f1 = np.mean([r['F1'] for r in all_results])
        
        print(f"\nAverage MOTA:      {avg_mota:.4f}")
        print(f"Average MOTP:      {avg_motp:.2f} pixels")
        print(f"Average Precision: {avg_precision:.4f}")
        print(f"Average Recall:    {avg_recall:.4f}")
        print(f"Average F1:        {avg_f1:.4f}")
        
        print("="*70 + "\n")


if __name__ == "__main__":
    main()