"""
Validate submission.json format.

Usage:
    python validate_submission.py submission.json
    python validate_submission.py submission.json --verbose
"""

import argparse
import json
from pathlib import Path


def validate_submission(submission_file, verbose=False):
    """
    Validate submission JSON format.
    
    Returns:
        tuple: (is_valid, errors, warnings, stats)
    """
    errors = []
    warnings = []
    stats = {
        'total_videos': 0,
        'videos_with_detections': 0,
        'videos_without_detections': 0,
        'total_detection_sequences': 0,
        'total_bboxes': 0,
        'min_frame': float('inf'),
        'max_frame': 0
    }
    
    # Load JSON
    try:
        with open(submission_file, 'r') as f:
            data = json.load(f)
    except Exception as e:
        errors.append(f"Failed to load JSON: {e}")
        return False, errors, warnings, stats
    
    # Check if it's a list
    if not isinstance(data, list):
        errors.append("Submission must be a list of video entries")
        return False, errors, warnings, stats
    
    stats['total_videos'] = len(data)
    
    # Check each video entry
    video_ids = set()
    for idx, entry in enumerate(data):
        # Check required fields
        if not isinstance(entry, dict):
            errors.append(f"Entry {idx} is not a dictionary")
            continue
        
        if 'video_id' not in entry:
            errors.append(f"Entry {idx} missing 'video_id'")
            continue
        
        if 'detections' not in entry:
            errors.append(f"Entry {idx} (video_id={entry['video_id']}) missing 'detections'")
            continue
        
        video_id = entry['video_id']
        
        # Check duplicate video_id
        if video_id in video_ids:
            errors.append(f"Duplicate video_id: {video_id}")
        video_ids.add(video_id)
        
        # Check detections
        detections = entry['detections']
        if not isinstance(detections, list):
            errors.append(f"video_id={video_id}: 'detections' must be a list")
            continue
        
        if len(detections) == 0:
            stats['videos_without_detections'] += 1
            if verbose:
                warnings.append(f"video_id={video_id}: No detections")
        else:
            stats['videos_with_detections'] += 1
            stats['total_detection_sequences'] += len(detections)
        
        # Check each detection sequence
        for det_idx, detection in enumerate(detections):
            if not isinstance(detection, dict):
                errors.append(f"video_id={video_id}, detection {det_idx} is not a dictionary")
                continue
            
            if 'bboxes' not in detection:
                errors.append(f"video_id={video_id}, detection {det_idx} missing 'bboxes'")
                continue
            
            bboxes = detection['bboxes']
            if not isinstance(bboxes, list):
                errors.append(f"video_id={video_id}, detection {det_idx}: 'bboxes' must be a list")
                continue
            
            if len(bboxes) == 0:
                warnings.append(f"video_id={video_id}, detection {det_idx}: Empty bboxes list")
            
            stats['total_bboxes'] += len(bboxes)
            
            # Check each bbox
            for bbox_idx, bbox in enumerate(bboxes):
                if not isinstance(bbox, dict):
                    errors.append(f"video_id={video_id}, detection {det_idx}, bbox {bbox_idx} is not a dictionary")
                    continue
                
                # Check required fields
                required_fields = ['frame', 'x1', 'y1', 'x2', 'y2']
                for field in required_fields:
                    if field not in bbox:
                        errors.append(f"video_id={video_id}, detection {det_idx}, bbox {bbox_idx} missing '{field}'")
                
                # Check types and values
                if 'frame' in bbox:
                    if not isinstance(bbox['frame'], int):
                        errors.append(f"video_id={video_id}, detection {det_idx}, bbox {bbox_idx}: 'frame' must be integer")
                    elif bbox['frame'] < 0:
                        errors.append(f"video_id={video_id}, detection {det_idx}, bbox {bbox_idx}: 'frame' must be >= 0")
                    else:
                        stats['min_frame'] = min(stats['min_frame'], bbox['frame'])
                        stats['max_frame'] = max(stats['max_frame'], bbox['frame'])
                
                for coord in ['x1', 'y1', 'x2', 'y2']:
                    if coord in bbox:
                        if not isinstance(bbox[coord], (int, float)):
                            errors.append(f"video_id={video_id}, detection {det_idx}, bbox {bbox_idx}: '{coord}' must be number")
                        elif bbox[coord] < 0:
                            errors.append(f"video_id={video_id}, detection {det_idx}, bbox {bbox_idx}: '{coord}' must be >= 0")
                
                # Check bbox validity
                if all(k in bbox for k in ['x1', 'x2', 'y1', 'y2']):
                    if bbox['x2'] <= bbox['x1']:
                        warnings.append(f"video_id={video_id}, detection {det_idx}, bbox {bbox_idx}: x2 <= x1")
                    if bbox['y2'] <= bbox['y1']:
                        warnings.append(f"video_id={video_id}, detection {det_idx}, bbox {bbox_idx}: y2 <= y1")
    
    # Fix stats
    if stats['min_frame'] == float('inf'):
        stats['min_frame'] = None
    
    is_valid = len(errors) == 0
    
    return is_valid, errors, warnings, stats


def main():
    parser = argparse.ArgumentParser(description='Validate submission JSON format')
    parser.add_argument('submission', type=Path, help='Path to submission.json')
    parser.add_argument('--verbose', '-v', action='store_true', 
                        help='Show detailed warnings')
    args = parser.parse_args()
    
    if not args.submission.exists():
        print(f"❌ Error: File not found: {args.submission}")
        return 1
    
    print(f"Validating {args.submission}...")
    print()
    
    is_valid, errors, warnings, stats = validate_submission(args.submission, args.verbose)
    
    # Print stats
    print("=" * 60)
    print("Statistics:")
    print("=" * 60)
    print(f"  Total videos: {stats['total_videos']}")
    print(f"  Videos with detections: {stats['videos_with_detections']}")
    print(f"  Videos without detections: {stats['videos_without_detections']}")
    print(f"  Total detection sequences: {stats['total_detection_sequences']}")
    print(f"  Total bounding boxes: {stats['total_bboxes']}")
    if stats['min_frame'] is not None:
        print(f"  Frame range: {stats['min_frame']} - {stats['max_frame']}")
    print()
    
    # Print errors
    if len(errors) > 0:
        print("=" * 60)
        print(f"❌ Errors ({len(errors)}):")
        print("=" * 60)
        for error in errors:
            print(f"  • {error}")
        print()
    
    # Print warnings
    if len(warnings) > 0:
        print("=" * 60)
        print(f"⚠️  Warnings ({len(warnings)}):")
        print("=" * 60)
        for warning in warnings:
            print(f"  • {warning}")
        print()
    
    # Final verdict
    print("=" * 60)
    if is_valid:
        print("✅ Submission is VALID!")
        if len(warnings) > 0:
            print(f"   (with {len(warnings)} warnings)")
    else:
        print("❌ Submission is INVALID!")
        print(f"   Found {len(errors)} errors")
    print("=" * 60)
    
    return 0 if is_valid else 1


if __name__ == "__main__":
    exit(main())

