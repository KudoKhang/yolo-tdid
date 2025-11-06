#!/bin/bash

# Example script to run demo
# Make sure to activate conda environment first: conda activate yolo-tdid

echo "=========================================="
echo "YOLO-TDID Demo Example"
echo "=========================================="
echo ""

# Check if conda environment is activated
if [[ "$CONDA_DEFAULT_ENV" != "yolo-tdid" ]]; then
    echo "⚠️  Warning: conda environment 'yolo-tdid' is not activated"
    echo "Please run: conda activate yolo-tdid"
    echo ""
    exit 1
fi

echo "✓ Conda environment 'yolo-tdid' is activated"
echo ""

# Check if reference folder exists
if [ ! -d "support_images" ]; then
    echo "❌ Error: 'support_images/' folder not found"
    echo ""
    echo "Please create a folder 'support_images/' with 3-5 reference images"
    echo "Example structure:"
    echo "  support_images/"
    echo "    ├── image1.jpg"
    echo "    ├── image2.jpg"
    echo "    └── image3.jpg"
    echo ""
    exit 1
fi

# Count images in reference folder
n_images=$(find support_images -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l)
echo "✓ Found $n_images reference images in 'support_images/'"
echo ""

# Check if test image exists
if [ ! -f "test_image.jpg" ] && [ ! -f "test_image.png" ]; then
    echo "❌ Error: Test image not found"
    echo "Please provide a test image named 'test_image.jpg' or 'test_image.png'"
    echo ""
    echo "Alternative: specify your image directly in the command:"
    echo "  python demo.py --reference support_images/ --image YOUR_IMAGE.jpg --output result.jpg"
    echo ""
    exit 1
fi

# Determine test image
if [ -f "test_image.jpg" ]; then
    TEST_IMAGE="test_image.jpg"
else
    TEST_IMAGE="test_image.png"
fi

echo "✓ Using test image: $TEST_IMAGE"
echo ""

echo "=========================================="
echo "Running detection..."
echo "=========================================="
echo ""

# Run demo
python demo.py \
    --reference support_images/ \
    --image "$TEST_IMAGE" \
    --output result.jpg \
    --box-color "0,255,0" \
    --box-thickness 2 \
    --conf-thresh 0.01

# Check if successful
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Success!"
    echo "=========================================="
    echo "Result saved to: result.jpg"
    echo ""
    echo "To view the result:"
    echo "  - Open 'result.jpg' with an image viewer"
    echo "  - Or run: python demo.py --reference support_images/ --image $TEST_IMAGE --show"
else
    echo ""
    echo "=========================================="
    echo "❌ Error occurred during detection"
    echo "=========================================="
    echo ""
    echo "Troubleshooting:"
    echo "  1. Make sure all dependencies are installed"
    echo "  2. Check if you have enough GPU memory (or use --cpu flag)"
    echo "  3. Try lowering --conf-thresh value"
    echo ""
fi

