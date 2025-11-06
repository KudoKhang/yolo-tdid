# Demo Files Summary

Các file đã được tạo để demo YOLO-TDID object detection.

## 📁 Files Created

### 1. `demo.py` - Main Demo Script
Script chính để detect object trong ảnh hoặc video sử dụng reference images.

**Features:**
- ✅ Detect object trong ảnh đơn
- ✅ Detect object trong video
- ✅ Sử dụng reference images (3-5 ảnh) làm template
- ✅ Visualize kết quả với bounding box và confidence score
- ✅ Hỗ trợ cả GPU và CPU
- ✅ Tùy chỉnh màu sắc, độ dày bounding box
- ✅ Điều chỉnh confidence threshold

### 2. `QUICKSTART.md` - Quick Start Guide
Hướng dẫn nhanh để bắt đầu sử dụng demo trong 5 phút.

### 3. `DEMO_README.md` - Detailed Documentation
Tài liệu chi tiết về cách sử dụng, các tham số, và troubleshooting.

### 4. `test_demo.sh` - Automated Test Script
Script tự động để test demo với TEgO dataset có sẵn.

### 5. `run_demo_example.sh` - Example Runner Script
Script example để chạy demo với custom images.

## 🚀 Quick Start

### Cách nhanh nhất:

```bash
# Activate environment
conda activate yolo-tdid

# Run automated test
./test_demo.sh
```

### Với ảnh của bạn:

```bash
conda activate yolo-tdid

python demo.py \
  --reference support_images/ \
  --image test.jpg \
  --output result.jpg
```

## 📖 Documentation Structure

```
QUICKSTART.md           # Bắt đầu nhanh (5 phút)
├── Activate conda env
├── Run test script
└── Basic examples

DEMO_README.md         # Tài liệu chi tiết
├── Installation
├── Usage examples
├── Parameters reference
├── Visualization options
└── Troubleshooting

demo.py               # Main script
├── Command-line interface
├── Image processing
├── Video processing
└── Visualization functions
```

## 🎯 Usage Scenarios

### Scenario 1: Test với data có sẵn
```bash
./test_demo.sh
```
→ Tạo demo với TEgO dataset, xem kết quả tại `demo_output/result.jpg`

### Scenario 2: Detect object trong ảnh
```bash
python demo.py --reference my_objects/ --image photo.jpg --output detected.jpg
```

### Scenario 3: Detect object trong video
```bash
python demo.py --reference my_objects/ --video video.mp4 --output output.mp4
```

### Scenario 4: Preview nhanh (không lưu)
```bash
python demo.py --reference my_objects/ --image photo.jpg --show
```

## 🔧 Key Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `--reference` | Folder chứa ảnh tham chiếu | `support_images/` |
| `--image` | Ảnh input | `test.jpg` |
| `--video` | Video input | `test.mp4` |
| `--output` | File output | `result.jpg` |
| `--show` | Hiển thị thay vì lưu | flag |
| `--conf-thresh` | Confidence threshold | `0.01` |
| `--yolo-size` | Model size (s/m/l) | `s` |
| `--cpu` | Dùng CPU | flag |
| `--box-color` | Màu box (B,G,R) | `"0,255,0"` |

## 📊 Architecture

```
Reference Images (3-5 ảnh)
    ↓
[YOLO-World Detection]
    ↓
[Crop & Extract Features (CLIP)]
    ↓
[Aggregate Embeddings]
    ↓
[TDID Model]
    ↓
Test Image/Video
    ↓
[Detection + Visualization]
    ↓
Output with Bounding Boxes
```

## 🎨 Visualization Examples

### Bounding Box Colors

```bash
# Green (default)
--box-color "0,255,0"

# Red
--box-color "0,0,255"

# Blue
--box-color "255,0,0"

# Yellow
--box-color "0,255,255"
```

### Confidence Threshold

```bash
# Strict (only high confidence)
--conf-thresh 0.1

# Default
--conf-thresh 0.01

# Permissive (show all detections)
--conf-thresh 0.001
```

## ⚠️ Important Notes

1. **First Run:**
   - Model download (~25MB YOLO + ~338MB CLIP)
   - Có thể mất 2-3 phút

2. **Reference Images:**
   - Nên dùng 3-5 ảnh
   - Ảnh rõ nét, object chiếm phần lớn khung hình
   - Nhiều góc độ khác nhau

3. **GPU Memory:**
   - YOLO-S: ~2GB VRAM
   - YOLO-M: ~4GB VRAM
   - YOLO-L: ~6GB VRAM
   - Dùng `--cpu` nếu không đủ VRAM

4. **Video Processing:**
   - Thời gian xử lý phụ thuộc vào:
     - Độ dài video
     - Resolution
     - GPU/CPU speed
   - Progress bar hiển thị nếu có tqdm

## 🔍 Troubleshooting Guide

| Problem | Solution |
|---------|----------|
| No detection | Giảm `--conf-thresh` |
| Out of memory | Dùng `--cpu` hoặc `--yolo-size s` |
| Slow processing | Dùng GPU hoặc `--yolo-size s` |
| Import error | `pip install -r requirements.txt` |
| CUDA not available | Dùng `--cpu` |

## 📝 Example Commands

```bash
# 1. Quick test with TEgO dataset
./test_demo.sh

# 2. Basic detection
python demo.py --reference support/ --image test.jpg --output result.jpg

# 3. Video detection
python demo.py --reference support/ --video input.mp4 --output output.mp4

# 4. Show result immediately
python demo.py --reference support/ --image test.jpg --show

# 5. Use CPU
python demo.py --reference support/ --image test.jpg --output result.jpg --cpu

# 6. Lower confidence threshold
python demo.py --reference support/ --image test.jpg --output result.jpg --conf-thresh 0.001

# 7. Custom visualization
python demo.py --reference support/ --image test.jpg --output result.jpg \
  --box-color "0,0,255" --box-thickness 3

# 8. Use larger model for better accuracy
python demo.py --reference support/ --image test.jpg --output result.jpg --yolo-size l
```

## 🎓 Next Steps

1. **Đọc QUICKSTART.md** để bắt đầu nhanh
2. **Chạy test_demo.sh** để xem demo hoạt động
3. **Đọc DEMO_README.md** để hiểu chi tiết các tham số
4. **Test với ảnh của bạn** và điều chỉnh parameters

## 📞 Support

Nếu gặp vấn đề:
1. Kiểm tra xem đã activate conda environment chưa
2. Đọc troubleshooting trong DEMO_README.md
3. Kiểm tra error messages trong terminal
4. Thử với `--cpu` flag nếu có GPU issues

---

**Happy Detecting! 🎯**

