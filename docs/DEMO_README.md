# YOLO-TDID Demo Guide

Demo script để detect object trong ảnh hoặc video sử dụng các ảnh tham chiếu (reference/support images).

## Cài đặt

1. Activate conda environment:
```bash
conda activate yolo-tdid
```

2. Kiểm tra các dependencies đã được cài đặt (nếu chưa, cài từ `requirements.txt`)

## Cách sử dụng

### 1. Chuẩn bị ảnh tham chiếu (Reference Images)

Tạo một folder chứa 3-5 ảnh của object bạn muốn detect. Ví dụ:
```
support_images/
  ├── object_1.jpg
  ├── object_2.jpg
  └── object_3.jpg
```

**Lưu ý:** Các ảnh nên chụp object từ nhiều góc độ khác nhau để tăng độ chính xác.

### 2. Detect trong ảnh

```bash
# Detect và lưu kết quả
python demo.py --reference support_images/ --image test.jpg --output result.jpg

# Detect và hiển thị kết quả (không lưu)
python demo.py --reference support_images/ --image test.jpg --show

# Sử dụng GPU (mặc định)
python demo.py --reference support_images/ --image test.jpg --output result.jpg

# Sử dụng CPU
python demo.py --reference support_images/ --image test.jpg --output result.jpg --cpu
```

### 3. Detect trong video

```bash
# Detect trong video và lưu kết quả
python demo.py --reference support_images/ --video input.mp4 --output output.mp4

# Tự động đặt tên output file
python demo.py --reference support_images/ --video input.mp4
# Sẽ tạo file: input_output.mp4
```

## Các tham số tùy chỉnh

### Model parameters
- `--yolo-size {s,m,l}`: Kích thước model YOLO (default: s)
  - `s`: Nhanh nhất, nhẹ nhất
  - `m`: Cân bằng
  - `l`: Chính xác nhất, chậm nhất

- `--margin N`: Margin khi crop detection (default: 15)
- `--conf-thresh X`: Ngưỡng confidence để hiển thị detection (default: 0.01)
- `--cpu`: Sử dụng CPU thay vì GPU

### Visualization parameters
- `--box-color "B,G,R"`: Màu bounding box theo định dạng BGR (default: "0,255,0" = xanh lá)
  - Đỏ: "0,0,255"
  - Xanh dương: "255,0,0"
  - Vàng: "0,255,255"
  - Tím: "255,0,255"

- `--box-thickness N`: Độ dày của bounding box (default: 2)

## Ví dụ đầy đủ

```bash
# Ví dụ 1: Detect trong ảnh với box màu đỏ
python demo.py \
  --reference support_images/ \
  --image test_image.jpg \
  --output result.jpg \
  --box-color "0,0,255" \
  --box-thickness 3 \
  --conf-thresh 0.1

# Ví dụ 2: Detect trong video với YOLO model size L
python demo.py \
  --reference support_images/ \
  --video test_video.mp4 \
  --output output_video.mp4 \
  --yolo-size l \
  --conf-thresh 0.05

# Ví dụ 3: Xem nhanh kết quả trên ảnh
python demo.py \
  --reference support_images/ \
  --image test.jpg \
  --show
```

## Cấu trúc output

- **Ảnh**: File ảnh với bounding box và confidence score
- **Video**: File video với bounding box được vẽ trên mỗi frame có detection

## Lưu ý

1. **Thời gian xử lý:**
   - Lần chạy đầu tiên sẽ download model (~25MB) và CLIP model (~338MB)
   - Xử lý video có thể mất thời gian tùy thuộc vào độ dài video và GPU

2. **GPU Memory:**
   - YOLO-S: ~2GB VRAM
   - YOLO-M: ~4GB VRAM
   - YOLO-L: ~6GB VRAM

3. **Chất lượng ảnh tham chiếu:**
   - Nên sử dụng 3-5 ảnh
   - Các ảnh nên rõ nét, object chiếm phần lớn khung hình
   - Chụp từ nhiều góc độ khác nhau

## Troubleshooting

### Không detect được object
- Giảm `--conf-thresh` (ví dụ: 0.001)
- Thêm nhiều ảnh tham chiếu hơn
- Kiểm tra chất lượng ảnh tham chiếu

### Out of memory error
- Sử dụng `--cpu` hoặc model size nhỏ hơn (`--yolo-size s`)

### Video output bị lag
- Đây là bình thường khi xử lý video, output file sẽ mượt

## Liên hệ

Nếu có vấn đề, vui lòng kiểm tra:
1. Đã activate đúng conda environment: `conda activate yolo-tdid`
2. Đã cài đủ dependencies trong `requirements.txt`
3. Có GPU driver nếu dùng GPU

