#!/bin/bash

# Test script for submit.py using existing data
# This creates a sample structure and runs submission

echo "=========================================="
echo "YOLO-TDID Submission Test"
echo "=========================================="
echo ""

# Check if conda environment is activated
if [[ "$CONDA_DEFAULT_ENV" != "yolo-tdid" ]]; then
    echo "⚠️  Warning: conda environment 'yolo-tdid' is not activated"
    echo "Activating yolo-tdid environment..."
    eval "$(conda shell.bash hook)"
    conda activate yolo-tdid
fi

echo "✓ Using conda environment: $CONDA_DEFAULT_ENV"
echo ""

# Check if data folder exists
if [ ! -d "data" ]; then
    echo "❌ Error: 'data/' folder not found"
    echo "Cannot create test samples"
    exit 1
fi

echo "Setting up test samples folder..."
rm -rf test_samples test_submission.json
mkdir -p test_samples

# Find available data folders
data_folders=(data/*/)
if [ ${#data_folders[@]} -eq 0 ]; then
    echo "❌ Error: No data folders found in data/"
    exit 1
fi

echo "Found data folders:"
for folder in "${data_folders[@]}"; do
    echo "  - $(basename $folder)"
done
echo ""

# Create test structure using first 2 available folders (or 1 if only 1 exists)
num_test_folders=$(min 2 ${#data_folders[@]})
count=0

for folder in "${data_folders[@]}"; do
    if [ $count -ge 2 ]; then
        break
    fi
    
    folder_name=$(basename "$folder")
    echo "Setting up test sample $((count+1)): $folder_name"
    
    # Create test folder
    test_folder="test_samples/${folder_name}"
    mkdir -p "$test_folder/object_images"
    
    # Check for video file
    video_found=false
    for video_pattern in "$folder"*.mp4 "$folder"*.avi "$folder"*.mov; do
        if [ -f "$video_pattern" ]; then
            cp "$video_pattern" "$test_folder/drone_video.mp4"
            video_found=true
            echo "  ✓ Copied video"
            break
        fi
    done
    
    if [ "$video_found" = false ]; then
        echo "  ⚠️  No video found, skipping this folder"
        continue
    fi
    
    # Check for images (try multiple possible locations)
    images_copied=0
    for img_dir in "$folder/img/target" "$folder/img" "$folder/object_images" "$folder/images"; do
        if [ -d "$img_dir" ]; then
            # Copy first 3 images
            image_count=0
            for img in "$img_dir"/*.{jpg,jpeg,png,JPG,JPEG,PNG} 2>/dev/null; do
                if [ -f "$img" ] && [ $image_count -lt 3 ]; then
                    cp "$img" "$test_folder/object_images/"
                    image_count=$((image_count + 1))
                    images_copied=$((images_copied + 1))
                fi
            done
            
            if [ $image_count -gt 0 ]; then
                echo "  ✓ Copied $image_count images from $(basename $img_dir)"
                break
            fi
        fi
    done
    
    if [ $images_copied -eq 0 ]; then
        echo "  ⚠️  No images found, skipping this folder"
        rm -rf "$test_folder"
        continue
    fi
    
    count=$((count + 1))
done

echo ""

if [ $count -eq 0 ]; then
    echo "❌ Error: Could not create any test samples"
    echo "Make sure your data folders contain videos and images"
    exit 1
fi

echo "✓ Created $count test sample(s) in test_samples/"
echo ""

echo "Test samples structure:"
tree test_samples/ 2>/dev/null || find test_samples/ -print
echo ""

echo "=========================================="
echo "Running submission..."
echo "=========================================="
echo ""

# Run submit.py
python submit.py \
    --samples test_samples/ \
    --output test_submission.json \
    --conf-thresh 0.01 \
    --yolo-size s

# Check if successful
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Submission completed successfully!"
    echo "=========================================="
    echo ""
    
    # Show submission file
    if [ -f "test_submission.json" ]; then
        echo "Submission file created: test_submission.json"
        echo ""
        echo "Content preview:"
        echo "----------------------------------------"
        head -n 50 test_submission.json
        echo "----------------------------------------"
        echo ""
        
        # Summary
        num_videos=$(python3 -c "import json; data=json.load(open('test_submission.json')); print(len(data))" 2>/dev/null)
        if [ ! -z "$num_videos" ]; then
            echo "Summary:"
            echo "  Total videos: $num_videos"
            echo ""
        fi
        
        echo "To view full file:"
        echo "  cat test_submission.json | jq ."
        echo "  # or"
        echo "  python3 -m json.tool test_submission.json"
    fi
    
    echo ""
    echo "Files created:"
    echo "  - test_samples/ (test data structure)"
    echo "  - test_submission.json (submission file)"
    echo ""
    echo "To run on your actual samples:"
    echo "  python submit.py --samples YOUR_SAMPLES/ --output submission.json"
    
else
    echo ""
    echo "=========================================="
    echo "❌ Error occurred during submission"
    echo "=========================================="
    echo ""
    echo "Please check the error messages above"
    exit 1
fi

