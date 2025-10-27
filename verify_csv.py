import csv
import cv2
import os
from collections import Counter
import argparse

def verify_csv(csv_file):
    """Verify CSV file and print statistics"""
    
    print(f"\n{'='*60}")
    print(f"Verifying CSV: {csv_file}")
    print(f"{'='*60}\n")
    
    if not os.path.exists(csv_file):
        print(f"❌ Error: File not found: {csv_file}")
        return
    
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        data = list(reader)
    
    if not data:
        print("❌ CSV file is empty!")
        return
    
    print(f"✓ Total entries: {len(data)}")
    
    # Check columns
    print(f"✓ Columns: {', '.join(data[0].keys())}")
    
    # Count videos
    if 'original_video_id' in data[0]:
        unique_videos = set(row['original_video_id'] for row in data)
        print(f"✓ Unique videos: {len(unique_videos)}")
    elif 'video_path' in data[0]:
        unique_videos = set(row['video_path'] for row in data)
        print(f"✓ Unique videos: {len(unique_videos)}")
    
    # Count classes
    if 'labels' in data[0]:
        label_counts = Counter(row['labels'] for row in data)
        print(f"\n📊 Label Distribution:")
        for label, count in sorted(label_counts.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0]):
            print(f"   Class {label}: {count} instances")
    elif 'class_name' in data[0]:
        class_counts = Counter(row['class_name'] for row in data)
        print(f"\n📊 Class Distribution:")
        for class_name, count in sorted(class_counts.items()):
            print(f"   {class_name}: {count} videos")
    
    # Check for missing files
    print(f"\n🔍 Checking file existence...")
    missing_files = []
    checked = 0
    max_check = 100  # Check first 100 to save time
    
    for row in data[:max_check]:
        path = row.get('path', row.get('video_path', ''))
        if path and not os.path.exists(path):
            missing_files.append(path)
        checked += 1
    
    if missing_files:
        print(f"❌ Found {len(missing_files)} missing files (checked first {checked}):")
        for f in missing_files[:5]:
            print(f"   - {f}")
        if len(missing_files) > 5:
            print(f"   ... and {len(missing_files) - 5} more")
    else:
        print(f"✓ All checked files exist (sampled {checked} files)")
    
    # Sample data
    print(f"\n📄 Sample entries:")
    for i, row in enumerate(data[:3]):
        print(f"\n   Entry {i+1}:")
        for key, value in row.items():
            print(f"      {key}: {value}")
    
    print(f"\n{'='*60}")
    print("✓ Verification complete!")
    print(f"{'='*60}\n")

def visualize_detections(csv_file, num_samples=5, output_folder='visualizations'):
    """Visualize bounding boxes on sample frames"""
    
    print(f"\n{'='*60}")
    print(f"Visualizing detections from: {csv_file}")
    print(f"{'='*60}\n")
    
    if not os.path.exists(csv_file):
        print(f"❌ Error: File not found: {csv_file}")
        return
    
    os.makedirs(output_folder, exist_ok=True)
    
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        data = list(reader)
    
    if 'path' not in data[0] or 'x1' not in data[0]:
        print("❌ This CSV doesn't contain detection data (missing 'path' or bounding boxes)")
        return
    
    # Get random samples
    import random
    samples = random.sample(data, min(num_samples, len(data)))
    
    class_colors = {}
    
    for idx, row in enumerate(samples):
        img_path = row['path']
        
        if not os.path.exists(img_path):
            print(f"⚠️  Skipping: {img_path} (not found)")
            continue
        
        # Read image
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️  Failed to read: {img_path}")
            continue
        
        # Draw bounding box
        x1 = int(float(row['x1']))
        y1 = int(float(row['y1']))
        x2 = int(float(row['x2']))
        y2 = int(float(row['y2']))
        label = row['labels']
        
        # Assign color per class
        if label not in class_colors:
            import random
            class_colors[label] = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255)
            )
        
        color = class_colors[label]
        
        # Draw rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label_text = f"Class {label}"
        cv2.putText(img, label_text, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Save image
        video_id = row.get('original_video_id', 'unknown').replace('/', '_')
        frame_id = row.get('frame_id', idx)
        output_path = os.path.join(output_folder, f"sample_{idx}_{video_id}_frame{frame_id}.jpg")
        cv2.imwrite(output_path, img)
        
        print(f"✓ Saved: {output_path}")
        print(f"   Label: {label}, BBox: ({x1},{y1}) to ({x2},{y2})")
    
    print(f"\n✓ Visualizations saved to: {output_folder}")

def compare_train_test_split(train_csv, test_csv):
    """Compare train and test splits"""
    
    print(f"\n{'='*60}")
    print("Comparing Train/Test Split")
    print(f"{'='*60}\n")
    
    with open(train_csv, 'r') as f:
        train_data = list(csv.DictReader(f))
    
    with open(test_csv, 'r') as f:
        test_data = list(csv.DictReader(f))
    
    print(f"Train entries: {len(train_data)}")
    print(f"Test entries: {len(test_data)}")
    print(f"Total: {len(train_data) + len(test_data)}")
    print(f"Train ratio: {len(train_data)/(len(train_data)+len(test_data))*100:.1f}%")
    
    # Check for overlap
    if 'original_video_id' in train_data[0]:
        train_videos = set(row['original_video_id'] for row in train_data)
        test_videos = set(row['original_video_id'] for row in test_data)
    elif 'video_path' in train_data[0]:
        train_videos = set(row['video_path'] for row in train_data)
        test_videos = set(row['video_path'] for row in test_data)
    else:
        print("⚠️  Cannot check video overlap (no video identifier found)")
        return
    
    overlap = train_videos.intersection(test_videos)
    
    print(f"\nTrain videos: {len(train_videos)}")
    print(f"Test videos: {len(test_videos)}")
    
    if overlap:
        print(f"❌ WARNING: {len(overlap)} videos appear in BOTH train and test!")
        print("   This will cause data leakage!")
        for vid in list(overlap)[:5]:
            print(f"   - {vid}")
    else:
        print("✓ No overlap between train and test sets (good!)")
    
    print(f"\n{'='*60}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Verify and visualize UCF24 CSV files')
    parser.add_argument('--csv', type=str, help='CSV file to verify')
    parser.add_argument('--train_csv', type=str, help='Training CSV file')
    parser.add_argument('--test_csv', type=str, help='Test CSV file')
    parser.add_argument('--visualize', action='store_true', 
                       help='Create visualizations of bounding boxes')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='Number of samples to visualize')
    parser.add_argument('--output_folder', type=str, default='visualizations',
                       help='Folder to save visualizations')
    
    args = parser.parse_args()
    
    if args.csv:
        verify_csv(args.csv)
        
        if args.visualize:
            visualize_detections(args.csv, args.num_samples, args.output_folder)
    
    if args.train_csv and args.test_csv:
        verify_csv(args.train_csv)
        verify_csv(args.test_csv)
        compare_train_test_split(args.train_csv, args.test_csv)
    
    if not args.csv and not (args.train_csv and args.test_csv):
        parser.print_help()