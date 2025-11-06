# Submission Workflow

Complete workflow để tạo submission file từ batch videos.

## 📁 Files Overview

| File | Mô tả |
|------|-------|
| `submit.py` | Main script để xử lý batch videos |
| `validate_submission.py` | Script validate format submission.json |
| `test_submit.sh` | Script test với data có sẵn |
| `SUBMISSION_GUIDE.md` | Hướng dẫn chi tiết |

## 🚀 Quick Start

### 1. Chuẩn bị data

Tạo folder structure:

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
│   │   └── ...
│   └── drone_video.mp4
└── ...
```

### 2. Chạy submission

```bash
conda activate yolo-tdid
python submit.py --samples samples/ --output submission.json
```

### 3. Validate

```bash
python validate_submission.py submission.json
```

### 4. Submit!

Upload `submission.json` lên platform.

## 🧪 Test với data có sẵn

```bash
# Tự động tạo test structure từ data/ folder
./test_submit.sh
```

Script này sẽ:
1. Tìm videos và images trong `data/` folder
2. Tạo test structure trong `test_samples/`
3. Chạy `submit.py` trên test data
4. Tạo `test_submission.json`

## 📝 Full Workflow Example

### Step 1: Organize your data

```bash
# Example với data có sẵn
mkdir -p samples/backpack_video/object_images
cp data/Backpack_0/drone_video_15.mp4 samples/backpack_video/drone_video.mp4
cp data/Backpack_0/img/target/*.jpg samples/backpack_video/object_images/
```

### Step 2: Run submission

```bash
conda activate yolo-tdid

python submit.py \
  --samples samples/ \
  --output submission.json \
  --conf-thresh 0.01 \
  --yolo-size s
```

**Output:**
```
Using device: cuda:0

Scanning samples/ for video folders...
Found 1 video folders:
  - backpack_video

Initializing model...
✓ Model initialized

============================================================
Processing 1/1: backpack_video
============================================================
Loading reference images from object_images/...
  ✓ Found 3 reference images
Creating detector...
Encoding reference objects...
  ✓ Encoding complete
Processing video: drone_video.mp4
Processing drone_video.mp4: 100%|█████████| 527/527 [00:19<00:00, 27.26it/s]
  ✓ Found 377 detections across 1 sequences

============================================================
Saving results to submission.json...
✓ Done!

Summary:
  Total videos processed: 1
  Videos with detections: 1
  Videos without detections: 0
  Total detection sequences: 1

Output saved to: submission.json
```

### Step 3: Validate submission

```bash
python validate_submission.py submission.json
```

**Output:**
```
Validating submission.json...

============================================================
Statistics:
============================================================
  Total videos: 1
  Videos with detections: 1
  Videos without detections: 0
  Total detection sequences: 1
  Total bounding boxes: 377
  Frame range: 0 - 526

============================================================
✅ Submission is VALID!
============================================================
```

### Step 4: Check content

```bash
# Preview
head -n 30 submission.json

# Or with pretty print
cat submission.json | jq .

# Or with Python
python3 -m json.tool submission.json
```

## 🎯 Common Use Cases

### Case 1: Basic submission

```bash
python submit.py --samples samples/ --output submission.json
```

### Case 2: Lower confidence threshold

```bash
# Để detect nhiều hơn, giảm threshold
python submit.py --samples samples/ --output submission.json --conf-thresh 0.001
```

### Case 3: Use CPU

```bash
# Nếu không có GPU hoặc out of memory
python submit.py --samples samples/ --output submission.json --cpu
```

### Case 4: Custom file names

```bash
# Nếu video/folder có tên khác
python submit.py \
  --samples samples/ \
  --output submission.json \
  --video-name "video.mp4" \
  --images-folder "support_images"
```

### Case 5: Resume after interruption

```bash
# Nếu bị gián đoạn giữa chừng
python submit.py \
  --samples samples/ \
  --output submission.json \
  --skip-existing
```

### Case 6: Batch processing large dataset

```bash
# Xử lý từng phần nếu dataset lớn
python submit.py --samples samples/batch1/ --output submission_batch1.json
python submit.py --samples samples/batch2/ --output submission_batch2.json

# Merge results
python merge_submissions.py submission_batch*.json --output submission.json
```

## 🔧 Parameters Reference

### submit.py

```bash
python submit.py [OPTIONS]

Required:
  --samples PATH              Root folder containing video folders

Optional:
  --output PATH               Output JSON file (default: submission.json)
  --yolo-size {s,m,l}        Model size (default: s)
  --conf-thresh FLOAT         Confidence threshold (default: 0.01)
  --margin INT                Crop margin (default: 15)
  --cpu                       Use CPU instead of GPU
  --skip-existing             Skip videos already in output file
  --video-name STR            Video filename (default: drone_video.mp4)
  --images-folder STR         Images folder name (default: object_images)
```

### validate_submission.py

```bash
python validate_submission.py SUBMISSION_FILE [OPTIONS]

Arguments:
  SUBMISSION_FILE            Path to submission.json

Optional:
  --verbose, -v              Show detailed warnings
```

## 📊 Performance Tips

### Speed Optimization

1. **Use GPU**: ~10-20x faster than CPU
   ```bash
   # Make sure CUDA is available
   python -c "import torch; print(torch.cuda.is_available())"
   ```

2. **Use smaller model**: YOLO-S is 2-3x faster than YOLO-L
   ```bash
   python submit.py --samples samples/ --yolo-size s
   ```

3. **Process in parallel**: Split dataset and run multiple processes
   ```bash
   # Terminal 1
   python submit.py --samples samples/part1/ --output sub1.json
   
   # Terminal 2
   python submit.py --samples samples/part2/ --output sub2.json
   ```

### Memory Optimization

1. **Use CPU if out of GPU memory**
   ```bash
   python submit.py --samples samples/ --cpu
   ```

2. **Use smaller model**
   ```bash
   python submit.py --samples samples/ --yolo-size s
   ```

3. **Process fewer videos at once**
   ```bash
   # Split into smaller batches
   ```

## ❗ Troubleshooting

### No video folders found

**Problem:**
```
❌ No video folders found in samples/
```

**Solution:**
1. Check folder structure matches expected format
2. Verify file names (default: `drone_video.mp4` and `object_images/`)
3. Use custom names if needed:
   ```bash
   python submit.py --samples samples/ --video-name "video.mp4" --images-folder "images"
   ```

### Out of memory

**Problem:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
```bash
# Use CPU
python submit.py --samples samples/ --cpu

# Or smaller model
python submit.py --samples samples/ --yolo-size s
```

### Validation errors

**Problem:**
```
❌ Submission is INVALID!
Found 5 errors
```

**Solution:**
1. Read error messages carefully
2. Check submission format
3. Fix and re-validate
4. Contact support if needed

### Process interrupted

**Problem:** Script stopped in the middle

**Solution:**
```bash
# Resume from where it stopped
python submit.py --samples samples/ --output submission.json --skip-existing
```

## 📚 Documentation

- **SUBMISSION_GUIDE.md**: Chi tiết về cách sử dụng
- **QUICKSTART.md**: Hướng dẫn demo nhanh
- **DEMO_README.md**: Demo với single image/video

## 🎓 Best Practices

1. **Test first**: Always test with 1-2 videos before processing full dataset
   ```bash
   ./test_submit.sh
   ```

2. **Validate always**: Always validate before submitting
   ```bash
   python validate_submission.py submission.json
   ```

3. **Backup results**: Keep backup of submission file
   ```bash
   cp submission.json submission_backup_$(date +%Y%m%d_%H%M%S).json
   ```

4. **Monitor progress**: Use screen/tmux for long runs
   ```bash
   screen -S submission
   python submit.py --samples samples/ --output submission.json
   # Ctrl+A, D to detach
   ```

5. **Check logs**: Review output for any warnings or errors

## 📞 Support

If you encounter issues:
1. Check error messages
2. Review documentation
3. Validate your data structure
4. Test with smaller dataset
5. Check GPU/memory availability

## ✅ Checklist

Before submission:

- [ ] Data organized in correct structure
- [ ] All videos have corresponding object_images folders
- [ ] Tested with `test_submit.sh` or small dataset
- [ ] submission.json created successfully
- [ ] Validated with `validate_submission.py`
- [ ] No errors in validation
- [ ] Reviewed statistics (videos processed, detections found)
- [ ] Backed up submission.json

Ready to submit! 🚀

---

**Good luck with your submission!** 🎯

