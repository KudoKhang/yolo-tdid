"""
Demo script for detecting objects in images or videos using reference images.
Usage:
    # Detect in an image:
    python demo.py --reference support_images/ --image test.jpg --output result.jpg
    
    # Detect in a video:
    python demo.py --reference support_images/ --video test.mp4 --output result.mp4
    
    # Show result instead of saving:
    python demo.py --reference support_images/ --image test.jpg --show

Note: Activate conda environment first: conda activate yolo-tdid
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

import torch
from torchvision.transforms import Compose, ToTensor, Resize
from torch.utils.data import Dataset

from models.yolow.yolow_adapter import YoloWModel
from models.yolow.utils import get_clip_encoders
from tdid.prompts import main_object_prompt
from tdid.tdid_from_crops import TDIDFromCrops
from tdid.aggregations import average_embeddings
from utils.pytorch import PadToSquare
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
        description='Detect objects using reference images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Input/Output
    parser.add_argument('--reference', type=Path, required=True, 
                        help='Folder containing reference images (support images)')
    parser.add_argument('--image', type=Path, default=None,
                        help='Input image to detect object in')
    parser.add_argument('--video', type=Path, default=None,
                        help='Input video to detect object in')
    parser.add_argument('--output', type=Path, default=None,
                        help='Output path (image or video)')
    parser.add_argument('--show', action='store_true',
                        help='Display result instead of saving')
    
    # Model parameters
    parser.add_argument('--yolo-size', default='s', choices=['s', 'm', 'l'],
                        help='YOLO model size (default: s)')
    parser.add_argument('--margin', type=int, default=15,
                        help='Margin for cropping detections (default: 15)')
    parser.add_argument('--conf-thresh', type=float, default=0.01,
                        help='Confidence threshold for detection (default: 0.01)')
    parser.add_argument('--cpu', action='store_true',
                        help='Use CPU instead of GPU')
    
    # Visualization
    parser.add_argument('--box-color', type=str, default='0,255,0',
                        help='Bounding box color in BGR format (default: 0,255,0 = green)')
    parser.add_argument('--box-thickness', type=int, default=2,
                        help='Bounding box thickness (default: 2)')
    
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
    
    print(f"Found {len(image_paths)} reference images:")
    for p in image_paths:
        print(f"  - {p.name}")
    
    return image_paths


def visualize_detection(image, bbox, conf, label="Object", color=(0, 255, 0), thickness=2):
    """
    Draw bounding box and label on image.
    
    Args:
        image: numpy array (BGR format)
        bbox: [x1, y1, x2, y2] in pixel coordinates
        conf: confidence score
        label: label text
        color: box color in BGR
        thickness: line thickness
    
    Returns:
        image with visualization
    """
    img = image.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    
    # Draw bounding box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    
    # Prepare label text
    text = f"{label}: {conf:.2f}"
    
    # Get text size for background
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
    
    # Draw background rectangle for text
    cv2.rectangle(img, (x1, y1 - text_height - baseline - 5), 
                  (x1 + text_width, y1), color, -1)
    
    # Draw text
    cv2.putText(img, text, (x1, y1 - baseline - 5), font, font_scale, 
                (255, 255, 255), font_thickness)
    
    return img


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
    
    return [x1, y1, x2, y2]


def process_image(tdid, image_path, conf_thresh=0.01, box_color=(0, 255, 0), 
                  box_thickness=2, use_bias=False):
    """Process a single image and return visualization."""
    # Load image
    img_pil = Image.open(image_path).convert('RGB')
    img_np = np.array(img_pil)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    
    # Predict
    with torch.inference_mode():
        pred = tdid.predict(img_pil, use_bias=use_bias)
        nms, nms_idx = non_max_suppression2(pred, conf_thres=conf_thresh, 
                                            iou_thres=0.5, max_det=1, 
                                            in_place=False)
    
    if len(nms) == 0 or len(nms[0]) == 0:
        print(f"  No detection (confidence below {conf_thresh})")
        return img_bgr, False
    
    nms = nms[0]
    
    # Get detection result
    bbox_norm = nms[0, :4].cpu().numpy()
    conf = nms[0, 4].item()
    
    # Convert bbox to pixel coordinates
    h, w = img_bgr.shape[:2]
    bbox_pixel = denormalize_bbox(bbox_norm, w, h)
    
    # Visualize
    result = visualize_detection(img_bgr, bbox_pixel, conf, 
                                  label="Target", color=box_color, 
                                  thickness=box_thickness)
    
    print(f"  Detection: confidence={conf:.3f}, bbox={[int(v) for v in bbox_pixel]}")
    
    return result, True


def process_video(tdid, video_path, output_path, conf_thresh=0.01, 
                  box_color=(0, 255, 0), box_thickness=2, use_bias=False):
    """Process video and save result."""
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    frame_idx = 0
    detections = 0
    
    try:
        import tqdm
        pbar = tqdm.tqdm(total=total_frames, desc="Processing video")
        use_tqdm = True
    except ImportError:
        use_tqdm = False
        print("Processing video...")
    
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
            
            # Visualize if detection exists
            if len(nms) > 0 and len(nms[0]) > 0:
                nms = nms[0]
                bbox_norm = nms[0, :4].cpu().numpy()
                conf = nms[0, 4].item()
                bbox_pixel = denormalize_bbox(bbox_norm, width, height)
                frame = visualize_detection(frame, bbox_pixel, conf, 
                                           label="Target", color=box_color, 
                                           thickness=box_thickness)
                detections += 1
            
            out.write(frame)
            frame_idx += 1
            
            if use_tqdm:
                pbar.update(1)
            elif frame_idx % 30 == 0:
                print(f"  Processed {frame_idx}/{total_frames} frames...")
    
    if use_tqdm:
        pbar.close()
    
    cap.release()
    out.release()
    
    print(f"Processed {frame_idx} frames, {detections} detections")
    print(f"Output saved to: {output_path}")


def main():
    args = parse_args()
    
    # Validate input
    if args.image is None and args.video is None:
        raise ValueError("Must provide either --image or --video")
    if args.image is not None and args.video is not None:
        raise ValueError("Cannot provide both --image and --video")
    if not args.show and args.output is None:
        raise ValueError("Must provide --output or --show")
    
    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")
    
    # Parse box color
    box_color = tuple([int(x) for x in args.box_color.split(',')])
    if len(box_color) != 3:
        raise ValueError("Box color must be in format 'B,G,R' (e.g., '0,255,0')")
    
    print("\n1. Loading reference images...")
    reference_paths = load_reference_images(args.reference)
    
    print("\n2. Initializing model...")
    model = YoloWModel(model_size=args.yolo_size, scale=21, device=device)
    img_enc, txt_enc = get_clip_encoders(True, device=device)
    img_enc.to(device)
    txt_enc.to(device)
    img_enc.eval()
    txt_enc.eval()
    
    print("\n3. Creating TDID detector...")
    tdid = TDIDFromCrops(
        model, 
        main_object_prompt(model, txt_enc, device), 
        img_enc, 
        average_embeddings,
        margin=args.margin,
        augmentations=False,
        WC_data=None,
    )
    
    print("\n4. Encoding reference objects...")
    reference_dataset = ReferenceDataset(reference_paths, class_idx=0)
    tdid.save_objects(reference_dataset)
    
    # Process image or video
    if args.image is not None:
        print(f"\n5. Processing image: {args.image}")
        result, detected = process_image(tdid, args.image, args.conf_thresh, 
                                         box_color, args.box_thickness)
        
        if args.show:
            cv2.imshow('Detection Result', result)
            print("\nPress any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            cv2.imwrite(str(args.output), result)
            print(f"\nResult saved to: {args.output}")
    
    else:  # video
        print(f"\n5. Processing video: {args.video}")
        if args.output is None:
            output_path = args.video.parent / f"{args.video.stem}_output.mp4"
        else:
            output_path = args.output
        
        process_video(tdid, args.video, output_path, args.conf_thresh, 
                     box_color, args.box_thickness)
    
    print("\n✓ Done!")


if __name__ == "__main__":
    main()

