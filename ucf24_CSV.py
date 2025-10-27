import os
import csv
from pathlib import Path
import argparse

def parse_label_file(label_file, bbox_format='xyxy'):
    """
    Parse a single label txt file
    Format: class_id x1 y1 x2 y2 (unnormalized) OR class_id x y w h
    Returns list of bounding boxes for that frame
    
    Args:
        label_file: path to txt file
        bbox_format: 'xyxy' for (x1,y1,x2,y2) or 'xywh' for (x,y,w,h)
    """
    bboxes = []
    if os.path.exists(label_file):
        with open(label_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        v1, v2, v3, v4 = map(float, parts[1:5])
                        
                        if bbox_format == 'xyxy':
                            # Format: class x1 y1 x2 y2
                            bboxes.append({
                                'class': class_id,
                                'x1': v1,
                                'y1': v2,
                                'x2': v3,
                                'y2': v4
                            })
                        else:  # xywh
                            # Format: class x y w h
                            bboxes.append({
                                'class': class_id,
                                'x1': v1,
                                'y1': v2,
                                'x2': v1 + v3,
                                'y2': v2 + v4
                            })
    return bboxes

def get_frame_number(filename):
    """Extract frame number from filename like '00001.jpg' -> 1"""
    return int(os.path.splitext(filename)[0])

def create_csv_for_slowfast(rgb_folder, labels_folder, output_csv, dataset_type='train', bbox_format='xyxy'):
    """
    Create CSV file in SlowFast format
    CSV Format: original_video_id video_id frame_id path labels boxes
    
    Args:
        bbox_format: 'xyxy' for (x1,y1,x2,y2) or 'xywh' for (x,y,w,h)
    """
    
    csv_data = []
    video_id_counter = 0
    
    # Get all class folders
    class_folders = sorted([d for d in os.listdir(rgb_folder) 
                           if os.path.isdir(os.path.join(rgb_folder, d))])
    
    print(f"Found {len(class_folders)} classes")
    
    for class_name in class_folders:
        class_rgb_path = os.path.join(rgb_folder, class_name)
        class_label_path = os.path.join(labels_folder, class_name)
        
        # Get all video folders in this class
        video_folders = sorted([d for d in os.listdir(class_rgb_path) 
                               if os.path.isdir(os.path.join(class_rgb_path, d))])
        
        print(f"Processing class '{class_name}': {len(video_folders)} videos")
        
        for video_name in video_folders:
            video_rgb_path = os.path.join(class_rgb_path, video_name)
            video_label_path = os.path.join(class_label_path, video_name)
            
            # Get all frame images
            frame_files = sorted([f for f in os.listdir(video_rgb_path) 
                                 if f.endswith('.jpg') or f.endswith('.png')])
            
            if not frame_files:
                continue
            
            print(f"  Video: {video_name} - {len(frame_files)} frames")
            
            # Process each frame
            for frame_file in frame_files:
                frame_rgb_file = os.path.join(video_rgb_path, frame_file)
                frame_number = get_frame_number(frame_file)
                
                # Get corresponding label file
                label_filename = os.path.splitext(frame_file)[0] + '.txt'
                label_file = os.path.join(video_label_path, label_filename)
                
                # Parse bounding boxes
                bboxes = parse_label_file(label_file, bbox_format)
                
                if bboxes:  # Only include frames with annotations
                    for bbox in bboxes:
                        # Bounding box is already in x1, y1, x2, y2 format from parse_label_file
                        x1 = bbox['x1']
                        y1 = bbox['y1']
                        x2 = bbox['x2']
                        y2 = bbox['y2']
                        
                        csv_data.append({
                            'original_video_id': f"{class_name}/{video_name}",
                            'video_id': video_id_counter,
                            'frame_id': frame_number,
                            'path': frame_rgb_file,
                            'labels': bbox['class'],
                            'x1': x1,
                            'y1': y1,
                            'x2': x2,
                            'y2': y2
                        })
            
            video_id_counter += 1
    
    # Write to CSV
    print(f"\nWriting {len(csv_data)} entries to {output_csv}")
    with open(output_csv, 'w', newline='') as csvfile:
        fieldnames = ['original_video_id', 'video_id', 'frame_id', 'path', 
                     'labels', 'x1', 'y1', 'x2', 'y2']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_data)
    
    print(f"CSV file created successfully: {output_csv}")
    return csv_data

def create_simple_classification_csv(rgb_folder, labels_folder, output_csv):
    """
    Create simplified CSV for classification (video-level labels)
    Format: video_path, label
    """
    csv_data = []
    
    class_folders = sorted([d for d in os.listdir(rgb_folder) 
                           if os.path.isdir(os.path.join(rgb_folder, d))])
    
    class_to_id = {class_name: idx for idx, class_name in enumerate(class_folders)}
    
    print(f"\nClass mapping:")
    for class_name, class_id in class_to_id.items():
        print(f"  {class_name}: {class_id}")
    
    for class_name in class_folders:
        class_rgb_path = os.path.join(rgb_folder, class_name)
        class_id = class_to_id[class_name]
        
        video_folders = sorted([d for d in os.listdir(class_rgb_path) 
                               if os.path.isdir(os.path.join(class_rgb_path, d))])
        
        for video_name in video_folders:
            video_rgb_path = os.path.join(class_rgb_path, video_name)
            
            csv_data.append({
                'video_path': video_rgb_path,
                'label': class_id,
                'class_name': class_name,
                'video_name': video_name
            })
    
    # Write to CSV
    print(f"\nWriting {len(csv_data)} video entries to {output_csv}")
    with open(output_csv, 'w', newline='') as csvfile:
        fieldnames = ['video_path', 'label', 'class_name', 'video_name']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_data)
    
    print(f"Classification CSV created: {output_csv}")

def split_train_test(csv_file, train_ratio=0.8):
    """Split CSV into train and test sets"""
    import random
    
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        data = list(reader)
    
    # Group by video_id or original_video_id
    video_groups = {}
    for row in data:
        vid_id = row.get('original_video_id', row.get('video_path'))
        if vid_id not in video_groups:
            video_groups[vid_id] = []
        video_groups[vid_id].append(row)
    
    # Split videos
    video_ids = list(video_groups.keys())
    random.shuffle(video_ids)
    
    split_idx = int(len(video_ids) * train_ratio)
    train_videos = video_ids[:split_idx]
    test_videos = video_ids[split_idx:]
    
    # Create train and test data
    train_data = []
    test_data = []
    
    for vid_id in train_videos:
        train_data.extend(video_groups[vid_id])
    
    for vid_id in test_videos:
        test_data.extend(video_groups[vid_id])
    
    # Write files
    base_name = os.path.splitext(csv_file)[0]
    train_file = f"{base_name}_train.csv"
    test_file = f"{base_name}_test.csv"
    
    fieldnames = data[0].keys()
    
    with open(train_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_data)
    
    with open(test_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_data)
    
    print(f"\nSplit complete:")
    print(f"  Train: {len(train_data)} entries ({len(train_videos)} videos) -> {train_file}")
    print(f"  Test: {len(test_data)} entries ({len(test_videos)} videos) -> {test_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create CSV files for UCF24 dataset')
    parser.add_argument('--rgb_folder', type=str, required=True,
                       help='Path to rgb-images folder')
    parser.add_argument('--labels_folder', type=str, required=True,
                       help='Path to labels folder')
    parser.add_argument('--output', type=str, default='ucf24_detection.csv',
                       help='Output CSV filename')
    parser.add_argument('--mode', type=str, default='detection',
                       choices=['detection', 'classification'],
                       help='Create CSV for detection or classification')
    parser.add_argument('--split', action='store_true',
                       help='Split into train/test sets')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Train/test split ratio (default: 0.8)')
    parser.add_argument('--bbox_format', type=str, default='xyxy',
                       choices=['xyxy', 'xywh'],
                       help='Bbox format: xyxy for (x1,y1,x2,y2) or xywh for (x,y,w,h). Default: xyxy')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("UCF24 CSV Generator for SlowFast")
    print("=" * 60)
    print(f"RGB folder: {args.rgb_folder}")
    print(f"Labels folder: {args.labels_folder}")
    print(f"Output: {args.output}")
    print(f"Mode: {args.mode}")
    print(f"Bbox format: {args.bbox_format}")
    print("=" * 60)
    
    if args.mode == 'detection':
        create_csv_for_slowfast(args.rgb_folder, args.labels_folder, args.output, bbox_format=args.bbox_format)
    else:
        create_simple_classification_csv(args.rgb_folder, args.labels_folder, args.output)
    
    if args.split:
        split_train_test(args.output, args.train_ratio)
    
    print("\n✓ Done!")