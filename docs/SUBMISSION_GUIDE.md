# Submission Guide

Hướng dẫn sử dụng `submit.py` để xử lý batch videos và tạo file submission.

## Cấu trúc thư mục

```
samples/
├── drone_video_001/
│   ├── object_images/
│   │   ├── img_1.jpg
│   │   ├── img_2.jpg
│   │   └── img_3.jpg
│   └── drone_video.mp4
├── drone_video_002/
│   ├── object_images/
│   │   ├── img_1.jpg
│   │   ├── img_2.jpg
│   │   └── img_3.jpg
│   └── drone_video.mp4
└── ...
```

**Lưu ý:**
- Mỗi folder con phải có tên là `video_id` (sẽ xuất hiện trong submission.json)
- Mỗi folder chứa:
  - 1 video file (mặc định: `drone_video.mp4`)
  - 1 folder chứa ảnh support (mặc định: `object_images/`)

## Cách sử dụng

### 1. Cơ bản

```bash
conda activate yolo-tdid
python submit.py --samples samples/ --output submission.json
```

### 2. Với parallel processing (nhanh hơn 2-4x)

```bash
# Xử lý 2-4 videos cùng lúc
python submit.py \
  --samples samples/ \
  --output submission.json \
  --workers 2
```

**Lưu ý:** 
- `--workers 2-4` phù hợp với hầu hết GPU
- Nếu bị CUDA out of memory, giảm workers hoặc dùng `--cpu`
- CPU: có thể dùng `--workers 4-8`

### 3. Với tùy chỉnh parameters

```bash
python submit.py \
  --samples samples/ \
  --output submission.json \
  --conf-thresh 0.01 \
  --yolo-size s \
  --margin 15 \
  --workers 2
```

### 4. Tên file/folder tùy chỉnh

```bash
python submit.py \
  --samples samples/ \
  --output submission.json \
  --video-name "video.mp4" \
  --images-folder "support_images"
```

### 5. Skip videos đã xử lý

```bash
python submit.py \
  --samples samples/ \
  --output submission.json \
  --skip-existing
```

Hữu ích khi muốn tiếp tục xử lý sau khi bị gián đoạn.

## Tham số

| Tham số | Mô tả | Mặc định |
|---------|-------|----------|
| `--samples` | Folder chứa các video folders | **required** |
| `--output` | File output JSON | `submission.json` |
| `--yolo-size` | Model size (s/m/l) | `s` |
| `--conf-thresh` | Confidence threshold | `0.01` |
| `--margin` | Margin khi crop | `15` |
| `--cpu` | Dùng CPU | flag |
| `--skip-existing` | Skip videos đã có trong output | flag |
| `--video-name` | Tên file video | `drone_video.mp4` |
| `--images-folder` | Tên folder ảnh | `object_images` |
| `--workers` | Số workers xử lý song song | `1` |

## Output Format

File `submission.json` có format:

```json
[
  {
    "video_id": "drone_video_001",
    "detections": [
      {
        "bboxes": [
          {"frame": 370, "x1": 422, "y1": 310, "x2": 470, "y2": 355},
          {"frame": 371, "x1": 424, "y1": 312, "x2": 468, "y2": 354}
        ]
      }
    ]
  },
  {
    "video_id": "drone_video_002",
    "detections": []
  }
]
```

**Giải thích:**
- `video_id`: Tên folder (sẽ match với ground truth)
- `detections`: List các detection sequences
  - `bboxes`: List các bounding boxes trong sequence
    - `frame`: Frame index (bắt đầu từ 0)
    - `x1, y1, x2, y2`: Tọa độ pixel của bounding box
- Nếu không detect được: `"detections": []`

## Ví dụ đầy đủ

### 1. Chuẩn bị data

```bash
# Tạo structure
mkdir -p samples/video_001/object_images
mkdir -p samples/video_002/object_images

# Copy video và ảnh support vào đúng vị trí
cp video1.mp4 samples/video_001/drone_video.mp4
cp img1.jpg img2.jpg img3.jpg samples/video_001/object_images/

cp video2.mp4 samples/video_002/drone_video.mp4
cp img4.jpg img5.jpg img6.jpg samples/video_002/object_images/
```

### 2. Chạy submission

```bash
conda activate yolo-tdid
python submit.py --samples samples/ --output submission.json
```

### 3. Output

```
Using device: cuda:0

Scanning samples/ for video folders...
Found 2 video folders:
  - video_001
  - video_002

Initializing model...
✓ Model initialized

============================================================
Processing 1/2: video_001
============================================================
Loading reference images from object_images/...
  ✓ Found 3 reference images
Creating detector...
Encoding reference objects...
  ✓ Encoding complete
Processing video: drone_video.mp4
Processing drone_video.mp4: 100%|████████████| 500/500 [00:20<00:00, 24.89it/s]
  ✓ Found 450 detections across 1 sequences

============================================================
Processing 2/2: video_002
============================================================
...

Summary:
  Total videos processed: 2
  Videos with detections: 2
  Videos without detections: 0
  Total detection sequences: 2

Output saved to: submission.json
```

## Troubleshooting

### ❌ No video folders found

**Vấn đề:** Không tìm thấy folder nào có video và object_images

**Giải pháp:**
1. Kiểm tra structure folder đúng chưa
2. Kiểm tra tên file video (mặc định: `drone_video.mp4`)
3. Kiểm tra tên folder ảnh (mặc định: `object_images`)

### ❌ Out of memory

**Giải pháp:**
```bash
# Dùng CPU
python submit.py --samples samples/ --output submission.json --cpu

# Hoặc model nhỏ hơn
python submit.py --samples samples/ --output submission.json --yolo-size s
```

### ❌ Too slow

**Giải pháp:**
- Dùng GPU
- Giảm confidence threshold để giảm số detections cần xử lý
- Dùng model nhỏ hơn (`--yolo-size s`)

### ⚠️ Process bị gián đoạn

**Giải pháp:**
```bash
# Tiếp tục từ chỗ dừng
python submit.py --samples samples/ --output submission.json --skip-existing
```

## Performance

**Ước tính thời gian xử lý (single worker):**
- 1 video 500 frames: ~20-30 giây (GPU), ~2-3 phút (CPU)
- 10 videos: ~5-10 phút (GPU)
- 100 videos: ~1-2 giờ (GPU)

**With parallel processing (`--workers 2-4`):**
- 10 videos: ~2-4 phút (GPU) - **Nhanh hơn 2-3x**
- 100 videos: ~20-40 phút (GPU) - **Nhanh hơn 2-3x**

**GPU Memory:**
- YOLO-S: ~2GB VRAM/worker
- YOLO-M: ~4GB VRAM/worker
- YOLO-L: ~6GB VRAM/worker
- Ví dụ: GPU 8GB VRAM → có thể dùng `--workers 2-3` với YOLO-S

## Tips

1. **Test trước với 1-2 videos:**
   ```bash
   # Tạo folder test với 1-2 videos
   python submit.py --samples test_samples/ --output test_submission.json
   ```

2. **Dùng parallel processing để nhanh hơn:**
   ```bash
   # GPU 8GB+ : dùng 2-3 workers
   python submit.py --samples samples/ --output submission.json --workers 2
   
   # GPU 12GB+ : dùng 3-4 workers
   python submit.py --samples samples/ --output submission.json --workers 4
   
   # CPU: dùng 4-8 workers
   python submit.py --samples samples/ --output submission.json --cpu --workers 4
   ```

3. **Điều chỉnh confidence threshold:**
   - Nếu miss nhiều detections: giảm `--conf-thresh` (ví dụ: 0.001)
   - Nếu có quá nhiều false positives: tăng `--conf-thresh` (ví dụ: 0.05)

4. **Backup kết quả:**
   ```bash
   # Backup submission.json sau khi xử lý
   cp submission.json submission_backup.json
   ```

## Validation

Sau khi tạo submission.json, kiểm tra:

```python
import json

# Load submission
with open('submission.json', 'r') as f:
    data = json.load(f)

# Check format
print(f"Total videos: {len(data)}")
for item in data:
    print(f"  - {item['video_id']}: {len(item['detections'])} detection sequences")
```

## Next Steps

1. ✅ Tạo submission.json
2. ✅ Validate format
3. ✅ Test trên sample data
4. ✅ Submit kết quả

Good luck! 🚀

