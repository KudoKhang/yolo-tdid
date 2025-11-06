# Quick Start Guide - YOLO-TDID Demo

Hướng dẫn nhanh để chạy demo detect object trong 5 phút.

## Bước 1: Activate Conda Environment ⚠️ **BẮT BUỘC**

```bash
conda activate yolo-tdid
```

**Lưu ý:** Bạn **PHẢI** activate environment này trước khi chạy bất kỳ lệnh nào. Nếu không, sẽ gặp lỗi import.

## Bước 2: Chạy Demo Test (Recommended)

Cách nhanh nhất để test demo với dataset có sẵn:

```bash
./test_demo.sh
```

Script này sẽ:
- Tự động tạo folder với 3 ảnh reference từ TEgO dataset
- Chạy detection trên 1 ảnh test
- Lưu kết quả vào `demo_output/result.jpg`

**Output:**
```
demo_support_images/    # 3 ảnh tham chiếu
demo_test_images/       # Ảnh test
demo_output/result.jpg  # Kết quả detection
```

## Bước 3: Test với ảnh của bạn

### Với ảnh đơn:

```bash
python demo.py \
  --reference YOUR_SUPPORT_FOLDER/ \
  --image YOUR_IMAGE.jpg \
  --output result.jpg
```

### Với video:

```bash
python demo.py \
  --reference YOUR_SUPPORT_FOLDER/ \
  --video YOUR_VIDEO.mp4 \
  --output output.mp4
```

### Xem ngay kết quả (không lưu):

```bash
python demo.py \
  --reference YOUR_SUPPORT_FOLDER/ \
  --image YOUR_IMAGE.jpg \
  --show
```

## Cấu trúc folder ảnh tham chiếu

```
support_folder/
  ├── object_image1.jpg
  ├── object_image2.jpg
  └── object_image3.jpg
```

**Tips:**
- Dùng 3-5 ảnh tham chiếu
- Ảnh nên rõ nét, object chiếm phần lớn khung hình
- Chụp từ nhiều góc độ khác nhau

## Các tham số hay dùng

| Tham số | Giá trị | Mô tả |
|---------|---------|-------|
| `--conf-thresh` | 0.01 (default) | Ngưỡng confidence, giảm nếu không detect được |
| `--yolo-size` | s/m/l | s=nhanh, l=chính xác |
| `--cpu` | flag | Dùng CPU thay vì GPU |
| `--box-color` | "B,G,R" | Màu box (VD: "0,0,255"=đỏ) |
| `--show` | flag | Hiển thị thay vì lưu |

## Examples

**1. Detection cơ bản:**
```bash
python demo.py --reference support_images/ --image test.jpg --output result.jpg
```

**2. Giảm ngưỡng để detect tốt hơn:**
```bash
python demo.py --reference support_images/ --image test.jpg --output result.jpg --conf-thresh 0.001
```

**3. Dùng CPU (không có GPU):**
```bash
python demo.py --reference support_images/ --image test.jpg --output result.jpg --cpu
```

**4. Box màu đỏ, dày hơn:**
```bash
python demo.py --reference support_images/ --image test.jpg --output result.jpg \
  --box-color "0,0,255" --box-thickness 3
```

**5. Process video:**
```bash
python demo.py --reference support_images/ --video input.mp4 --output output.mp4
```

## Troubleshooting

### ❌ No detection found
**Giải pháp:**
```bash
# Giảm confidence threshold
python demo.py --reference ... --image ... --output ... --conf-thresh 0.001
```

### ❌ Out of memory
**Giải pháp:**
```bash
# Dùng CPU hoặc model nhỏ hơn
python demo.py --reference ... --image ... --output ... --cpu
# hoặc
python demo.py --reference ... --image ... --output ... --yolo-size s
```

### ❌ CUDA not available
**Giải pháp:**
```bash
# Dùng CPU
python demo.py --reference ... --image ... --output ... --cpu
```

### ❌ Import error
**Giải pháp:**
```bash
# Cài lại dependencies
conda activate yolo-tdid
pip install -r requirements.txt
```

## Xem thêm

- Hướng dẫn chi tiết: [DEMO_README.md](DEMO_README.md)
- Code documentation: Xem docstrings trong `demo.py`

## Performance

**Lần chạy đầu tiên:**
- Download model YOLO (~25MB) và CLIP (~338MB)
- Có thể mất 2-3 phút

**Lần chạy tiếp theo:**
- Ảnh: ~1-2 giây/ảnh (GPU), ~5-10 giây/ảnh (CPU)
- Video: Phụ thuộc độ dài và resolution

## Requirements

- Python 3.10+
- CUDA (optional, cho GPU)
- Conda environment: `yolo-tdid`
- ~4GB RAM (CPU) hoặc ~2GB VRAM (GPU)

