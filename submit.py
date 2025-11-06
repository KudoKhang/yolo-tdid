"""
Submission script for batch processing drone videos.

Usage:
    python submit.py --samples samples/ --output submission.json
    
    # With custom parameters
    python submit.py --samples samples/ --output submission.json --conf-thresh 0.01 --yolo-size s

Structure:
    samples/
        ├── drone_video_001/
        │   ├── object_images/
        │   │   ├── img_1.jpg
        │   │   └── ...
        │   └── drone_video.mp4
        └── drone_video_002/
            └── ...
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import cv2
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset

from models.yolow.yolow_adapter import YoloWModel
from models.yolow.utils import get_clip_encoders
from tdid.prompts import main_object_prompt
from tdid.tdid_from_crops import TDIDFromCrops
from tdid.aggregations import average_embeddings
from utils.nms import non_max_suppression2


class ReferenceDataset(Dataset):
    """Simple dataset for reference images."""
    def __init__(self, image_paths, class_idx=0):
        self.image_paths = image_paths
        self.class_idx = class_idx
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return {
            "raw image": img,
            "class_idx": self.class_idx
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description='Batch process drone videos for submission',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('--samples', type=Path, required=True,
                        help='Root folder containing video folders')
    parser.add_argument('--output', type=Path, default=Path('submission.json'),
                        help='Output JSON file (default: submission.json)')
    
    # Model parameters
    parser.add_argument('--yolo-size', default='s', choices=['s', 'm', 'l'],
                        help='YOLO model size (default: s)')
    parser.add_argument('--margin', type=int, default=15,
                        help='Margin for cropping detections (default: 15)')
    parser.add_argument('--conf-thresh', type=float, default=0.01,
                        help='Confidence threshold for detection (default: 0.01)')
    parser.add_argument('--cpu', action='store_true',
                        help='Use CPU instead of GPU')
    
    # Processing options
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip videos that already have results in output file')
    parser.add_argument('--video-name', type=str, default='drone_video.mp4',
                        help='Name of video file in each folder (default: drone_video.mp4)')
    parser.add_argument('--images-folder', type=str, default='object_images',
                        help='Name of images folder in each folder (default: object_images)')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of parallel workers (default: 1, use 2-4 for faster processing)')
    
    return parser.parse_args()


def load_reference_images(folder_path):
    """Load all images from reference folder."""
    folder = Path(folder_path)
    if not folder.exists():
        raise ValueError(f"Reference folder does not exist: {folder}")
    
    # Support common image formats
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(folder.glob(ext))
    
    image_paths = sorted(image_paths)
    
    if len(image_paths) == 0:
        raise ValueError(f"No images found in {folder}")
    
    return image_paths


def denormalize_bbox(bbox_norm, img_width, img_height, scale=21):
    """
    Convert normalized bbox to pixel coordinates.
    
    Args:
        bbox_norm: [x1, y1, x2, y2] in normalized coordinates [0, 1]
        img_width, img_height: original image dimensions
        scale: model scale factor (default 21)
    
    Returns:
        [x1, y1, x2, y2] in pixel coordinates
    """
    # The image is padded to square and resized to scale*32
    max_dim = max(img_width, img_height)
    
    # Calculate padding
    if img_width > img_height:
        pad_top = (img_width - img_height) // 2
        pad_left = 0
    else:
        pad_top = 0
        pad_left = (img_height - img_width) // 2
    
    # Convert from normalized to pixel coordinates in padded space
    x1 = bbox_norm[0] * max_dim - pad_left
    y1 = bbox_norm[1] * max_dim - pad_top
    x2 = bbox_norm[2] * max_dim - pad_left
    y2 = bbox_norm[3] * max_dim - pad_top
    
    # Clip to image boundaries
    x1 = max(0, min(x1, img_width))
    x2 = max(0, min(x2, img_width))
    y1 = max(0, min(y1, img_height))
    y2 = max(0, min(y2, img_height))
    
    return [int(x1), int(y1), int(x2), int(y2)]


def process_video(tdid, video_path, conf_thresh=0.01, use_bias=False, show_progress=True):
    """
    Process video and return detections.
    
    Args:
        show_progress: If True, show progress bar (disable for parallel processing)
    
    Returns:
        list: List of detection dicts with frame, x1, y1, x2, y2
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    detections = []
    frame_idx = 0
    
    use_tqdm = False
    pbar = None
    if show_progress:
        try:
            import tqdm
            pbar = tqdm.tqdm(total=total_frames, desc=f"Processing {video_path.name}")
            use_tqdm = True
        except ImportError:
            pass
    
    with torch.inference_mode():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to PIL Image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            
            # Predict
            pred = tdid.predict(img_pil, use_bias=use_bias)
            nms, nms_idx = non_max_suppression2(pred, conf_thres=conf_thresh, 
                                                iou_thres=0.5, max_det=1, 
                                                in_place=False)
            
            # Record detection if exists
            if len(nms) > 0 and len(nms[0]) > 0:
                nms = nms[0]
                bbox_norm = nms[0, :4].cpu().numpy()
                conf = nms[0, 4].item()
                bbox_pixel = denormalize_bbox(bbox_norm, width, height)
                
                detections.append({
                    "frame": frame_idx,
                    "x1": bbox_pixel[0],
                    "y1": bbox_pixel[1],
                    "x2": bbox_pixel[2],
                    "y2": bbox_pixel[3],
                    "confidence": float(conf)  # Extra info, not in submission format
                })
            
            frame_idx += 1
            
            if use_tqdm and pbar:
                pbar.update(1)
    
    if use_tqdm and pbar:
        pbar.close()
    
    cap.release()
    
    return detections


def find_video_folders(samples_dir, video_name='drone_video.mp4', images_folder='object_images'):
    """
    Find all folders containing video and object images.
    
    Returns:
        list of dict: [{'folder': Path, 'video': Path, 'images': Path, 'video_id': str}, ...]
    """
    samples_dir = Path(samples_dir)
    if not samples_dir.exists():
        raise ValueError(f"Samples directory does not exist: {samples_dir}")
    
    video_folders = []
    
    # Find all subdirectories
    for folder in sorted(samples_dir.iterdir()):
        if not folder.is_dir():
            continue
        
        video_path = folder / video_name
        images_path = folder / images_folder
        
        if video_path.exists() and images_path.exists():
            video_id = folder.name
            video_folders.append({
                'folder': folder,
                'video': video_path,
                'images': images_path,
                'video_id': video_id
            })
    
    return video_folders


def group_detections(detections_list):
    """
    Group consecutive detections into detection sequences.
    
    This groups detections that appear in consecutive or near-consecutive frames
    into a single detection sequence.
    
    Args:
        detections_list: List of detection dicts with frame, x1, y1, x2, y2
    
    Returns:
        List of detection groups, each containing list of bboxes
    """
    if len(detections_list) == 0:
        return []
    
    # Sort by frame
    detections_list = sorted(detections_list, key=lambda x: x['frame'])
    
    # For now, treat all detections as one sequence
    # You can implement more sophisticated grouping logic here
    bboxes = []
    for det in detections_list:
        bboxes.append({
            "frame": det["frame"],
            "x1": det["x1"],
            "y1": det["y1"],
            "x2": det["x2"],
            "y2": det["y2"]
        })
    
    return [{"bboxes": bboxes}] if len(bboxes) > 0 else []


def process_one_video(vf, model, img_enc, txt_enc, args, idx, total, print_lock):
    """
    Process a single video.
    
    Args:
        vf: Video folder dict with 'video_id', 'video', 'images'
        model: YOLO model
        img_enc: Image encoder
        txt_enc: Text encoder
        args: Command line arguments
        idx: Current video index (for display)
        total: Total number of videos
        print_lock: Threading lock for synchronized printing
    
    Returns:
        dict: Result dict with 'video_id' and 'detections'
    """
    video_id = vf['video_id']
    
    try:
        with print_lock:
            print(f"{'='*60}")
            print(f"[{idx}/{total}] Processing: {video_id}")
            print(f"{'='*60}")
        
        # Load reference images
        with print_lock:
            print(f"[{video_id}] Loading reference images from {vf['images'].name}/...")
        reference_paths = load_reference_images(vf['images'])
        with print_lock:
            print(f"[{video_id}]   ✓ Found {len(reference_paths)} reference images")
        
        # Create TDID detector
        with print_lock:
            print(f"[{video_id}] Creating detector...")
        tdid = TDIDFromCrops(
            model, 
            main_object_prompt(model, txt_enc, args.device), 
            img_enc, 
            average_embeddings,
            margin=args.margin,
            augmentations=False,
            WC_data=None,
        )
        
        # Encode reference objects
        with print_lock:
            print(f"[{video_id}] Encoding reference objects...")
        reference_dataset = ReferenceDataset(reference_paths, class_idx=0)
        tdid.save_objects(reference_dataset)
        with print_lock:
            print(f"[{video_id}]   ✓ Encoding complete")
        
        # Process video
        with print_lock:
            print(f"[{video_id}] Processing video: {vf['video'].name}")
        # Disable progress bar for parallel processing (workers > 1)
        show_progress = (args.workers == 1)
        detections_list = process_video(tdid, vf['video'], args.conf_thresh, show_progress=show_progress)
        
        # Group detections
        detections_grouped = group_detections(detections_list)
        
        with print_lock:
            print(f"[{video_id}]   ✓ Found {len(detections_list)} detections across {len(detections_grouped)} sequences")
            print()
        
        # Return result
        return {
            "video_id": video_id,
            "detections": detections_grouped,
            "success": True
        }
        
    except Exception as e:
        with print_lock:
            print(f"[{video_id}]   ❌ Error: {e}")
            print()
        
        # Still return entry with no detections
        return {
            "video_id": video_id,
            "detections": [],
            "success": False,
            "error": str(e)
        }


def main():
    args = parse_args()
    
    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    args.device = device  # Add device to args for convenience
    print(f"Using device: {device}")
    print()
    
    # Find all video folders
    print(f"Scanning {args.samples} for video folders...")
    video_folders = find_video_folders(args.samples, args.video_name, args.images_folder)
    
    if len(video_folders) == 0:
        print(f"❌ No video folders found in {args.samples}")
        print(f"Expected structure:")
        print(f"  {args.samples}/")
        print(f"    └── <video_folder>/")
        print(f"        ├── {args.images_folder}/")
        print(f"        └── {args.video_name}")
        return
    
    print(f"Found {len(video_folders)} video folders:")
    for vf in video_folders:
        print(f"  - {vf['video_id']}")
    print()
    
    # Load existing results if skip-existing is enabled
    existing_results = {}
    if args.skip_existing and args.output.exists():
        with open(args.output, 'r') as f:
            existing_data = json.load(f)
            for item in existing_data:
                existing_results[item['video_id']] = item
        print(f"Loaded {len(existing_results)} existing results from {args.output}")
        print()
    
    # Filter out already processed videos
    videos_to_process = []
    for vf in video_folders:
        if args.skip_existing and vf['video_id'] in existing_results:
            print(f"⏭️  Skipping {vf['video_id']} (already in results)")
        else:
            videos_to_process.append(vf)
    
    if len(videos_to_process) < len(video_folders):
        print()
    
    # Initialize model (once for all videos, shared across threads)
    print("Initializing model...")
    model = YoloWModel(model_size=args.yolo_size, scale=21, device=device)
    img_enc, txt_enc = get_clip_encoders(True, device=device)
    img_enc.to(device)
    txt_enc.to(device)
    img_enc.eval()
    txt_enc.eval()
    print("✓ Model initialized")
    print()
    
    # Determine number of workers
    num_workers = args.workers
    if num_workers > 1 and device.type == 'cuda':
        print(f"⚠️  Note: Using {num_workers} workers with GPU. Make sure you have enough VRAM.")
        print(f"   If you encounter CUDA out of memory errors, reduce --workers or use --cpu")
        print()
    
    print(f"Processing {len(videos_to_process)} video(s) with {num_workers} worker(s)...")
    print()
    
    # Process videos
    results_dict = {}
    print_lock = threading.Lock()
    
    if num_workers == 1:
        # Sequential processing (original behavior)
        for idx, vf in enumerate(videos_to_process, 1):
            result = process_one_video(vf, model, img_enc, txt_enc, args, idx, len(videos_to_process), print_lock)
            results_dict[result['video_id']] = result
    else:
        # Parallel processing with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            future_to_vf = {}
            for idx, vf in enumerate(videos_to_process, 1):
                future = executor.submit(
                    process_one_video, 
                    vf, model, img_enc, txt_enc, args, 
                    idx, len(videos_to_process), print_lock
                )
                future_to_vf[future] = vf
            
            # Collect results as they complete
            for future in as_completed(future_to_vf):
                result = future.result()
                results_dict[result['video_id']] = result
    
    # Combine results with existing results in original order
    results = []
    for vf in video_folders:
        video_id = vf['video_id']
        if video_id in existing_results:
            results.append(existing_results[video_id])
        elif video_id in results_dict:
            # Remove internal fields before adding to final results
            result = results_dict[video_id]
            results.append({
                "video_id": result["video_id"],
                "detections": result["detections"]
            })
    
    # Save results
    print(f"{'='*60}")
    print(f"Saving results to {args.output}...")
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Done!")
    print()
    
    # Summary
    total_videos = len(results)
    videos_with_detections = sum(1 for r in results if len(r['detections']) > 0)
    total_detections = sum(len(r['detections']) for r in results)
    
    print("Summary:")
    print(f"  Total videos processed: {total_videos}")
    print(f"  Videos with detections: {videos_with_detections}")
    print(f"  Videos without detections: {total_videos - videos_with_detections}")
    print(f"  Total detection sequences: {total_detections}")
    print()
    print(f"Output saved to: {args.output}")


if __name__ == "__main__":
    main()

