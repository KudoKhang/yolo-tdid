#!/bin/bash

# Quick test script for demo using TEgO dataset
# This script will:
# 1. Create a support_images folder with 3 reference images
# 2. Test detection on a different image from the same object class
# 3. Show the result

echo "=========================================="
echo "YOLO-TDID Demo Quick Test"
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

# Check if TEgO dataset exists
if [ ! -d "TEgO" ]; then
    echo "❌ Error: TEgO dataset not found"
    echo "Please make sure TEgO dataset is available in the current directory"
    exit 1
fi

echo "✓ TEgO dataset found"
echo ""

# Create demo folders
echo "Setting up demo folders..."
rm -rf demo_support_images demo_test_images demo_output
mkdir -p demo_support_images demo_test_images demo_output

# Select a specific object from training set for support images
# Using images from S1_PS_H_train (sighted, portrait, hand)
TRAIN_DIR="TEgO/Training/Images/in-the-vanilla/S1_PS_H_train"
TEST_DIR="TEgO/Testing/Images/in-the-vanilla/S1_PS_H_test"

# Get first 3 images for support (reference)
echo "Copying 3 support images from training set..."
counter=0
for img in "$TRAIN_DIR"/*.jpg; do
    if [ $counter -lt 3 ]; then
        cp "$img" "demo_support_images/support_$counter.jpg"
        echo "  ✓ Copied: $(basename $img)"
        counter=$((counter + 1))
    else
        break
    fi
done

# Get 1 test image from test set
echo ""
echo "Copying 1 test image from test set..."
TEST_IMAGE=$(find "$TEST_DIR" -name "*.jpg" | head -n 1)
cp "$TEST_IMAGE" "demo_test_images/test.jpg"
echo "  ✓ Copied: $(basename $TEST_IMAGE)"

echo ""
echo "=========================================="
echo "Running detection on test image..."
echo "=========================================="
echo ""

# Run demo
python demo.py \
    --reference demo_support_images/ \
    --image demo_test_images/test.jpg \
    --output demo_output/result.jpg \
    --box-color "0,255,0" \
    --conf-thresh 0.01

# Check if successful
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Detection completed successfully!"
    echo "=========================================="
    echo ""
    echo "Files created:"
    echo "  - Support images: demo_support_images/"
    echo "  - Test image: demo_test_images/test.jpg"
    echo "  - Result: demo_output/result.jpg"
    echo ""
    echo "To view the result:"
    echo "  eog demo_output/result.jpg   # or any image viewer"
    echo ""
    echo "To test with your own images:"
    echo "  python demo.py --reference YOUR_FOLDER/ --image YOUR_IMAGE.jpg --output result.jpg"
    echo ""
else
    echo ""
    echo "=========================================="
    echo "❌ Error occurred during detection"
    echo "=========================================="
    echo ""
    echo "Please check the error messages above"
    exit 1
fi

