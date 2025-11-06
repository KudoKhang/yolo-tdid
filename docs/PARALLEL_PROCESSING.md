# Parallel Processing Guide

Guide về tính năng xử lý song song (parallel processing) trong `submit.py`.

## 🚀 Overview

Tính năng `--workers` cho phép xử lý nhiều videos cùng lúc, **tăng tốc 2-4x** so với xử lý tuần tự.

### Khi nào nên dùng?

✅ **Nên dùng khi:**
- Có nhiều videos (>5 videos)
- GPU có đủ VRAM (>6GB)
- Muốn hoàn thành nhanh

❌ **Không nên dùng khi:**
- Có ít videos (<3 videos)
- GPU có ít VRAM (<4GB)
- Gặp CUDA out of memory

## 💡 How It Works

### Architecture

```
Main Thread
    ├── Load Model (shared across all workers)
    ├── ThreadPoolExecutor
    │   ├── Worker 1 → Process Video 1
    │   ├── Worker 2 → Process Video 2  
    │   ├── Worker 3 → Process Video 3
    │   └── Worker 4 → Process Video 4
    └── Collect Results
```

**Key Points:**
- Model được load **1 lần duy nhất** và share giữa workers
- Sử dụng **ThreadPoolExecutor** (thread-safe với PyTorch CUDA)
- Mỗi worker xử lý 1 video độc lập
- Thread-safe printing với lock

## 📊 Performance Comparison

### Single Worker (Default)

```bash
python submit.py --samples samples/ --output submission.json
```

| Videos | Time (GPU) | Time (CPU) |
|--------|-----------|-----------|
| 10     | ~5-10 min | ~30-40 min |
| 50     | ~25-50 min | ~2-3 hours |
| 100    | ~1-2 hours | ~4-6 hours |

### Multiple Workers

```bash
python submit.py --samples samples/ --output submission.json --workers 4
```

| Videos | Workers | Time (GPU) | Speedup |
|--------|---------|-----------|---------|
| 10     | 2       | ~3-5 min  | **2x** |
| 10     | 4       | ~2-3 min  | **3x** |
| 50     | 2       | ~15-25 min | **2x** |
| 50     | 4       | ~10-15 min | **3x** |
| 100    | 2       | ~30-50 min | **2x** |
| 100    | 4       | ~20-30 min | **3-4x** |

## 🎯 Usage Examples

### Basic Parallel Processing

```bash
# 2 workers (safe for most GPUs)
python submit.py --samples samples/ --output submission.json --workers 2
```

### Optimal Settings by GPU

#### GPU 4GB VRAM
```bash
# Conservative: 1-2 workers with small model
python submit.py --samples samples/ --yolo-size s --workers 1
```

#### GPU 8GB VRAM
```bash
# Recommended: 2-3 workers
python submit.py --samples samples/ --yolo-size s --workers 2
```

#### GPU 12GB+ VRAM
```bash
# Optimal: 3-4 workers
python submit.py --samples samples/ --yolo-size s --workers 4
```

#### CPU Only
```bash
# Can use more workers (limited by CPU cores)
python submit.py --samples samples/ --cpu --workers 4
```

### Advanced Usage

```bash
# Maximum performance
python submit.py \
  --samples samples/ \
  --output submission.json \
  --workers 4 \
  --yolo-size s \
  --conf-thresh 0.01

# Resume interrupted processing with parallel
python submit.py \
  --samples samples/ \
  --output submission.json \
  --workers 2 \
  --skip-existing
```

## ⚙️ Configuration Guidelines

### Choosing Number of Workers

**Rule of thumb:**
```
workers = GPU_VRAM_GB / MODEL_VRAM_REQUIREMENT

Model VRAM Requirements:
- YOLO-S: ~2GB
- YOLO-M: ~4GB  
- YOLO-L: ~6GB

Examples:
- GPU 8GB + YOLO-S: workers = 8 / 2 = 4 ✅
- GPU 8GB + YOLO-M: workers = 8 / 4 = 2 ✅
- GPU 8GB + YOLO-L: workers = 8 / 6 = 1 ✅
```

### GPU Memory Considerations

| GPU | Model | Max Workers | Notes |
|-----|-------|-------------|-------|
| RTX 3060 (12GB) | YOLO-S | 4-5 | Optimal |
| RTX 3070 (8GB) | YOLO-S | 3-4 | Good |
| RTX 3080 (10GB) | YOLO-S | 4-5 | Optimal |
| RTX 4090 (24GB) | YOLO-S | 8-10 | Excellent |
| RTX 3060 (12GB) | YOLO-M | 2-3 | Good |
| RTX 3060 (12GB) | YOLO-L | 1-2 | Conservative |

## 🔧 Troubleshooting

### Problem: CUDA out of memory

**Error:**
```
RuntimeError: CUDA out of memory. Tried to allocate ...
```

**Solutions:**

1. **Reduce workers:**
   ```bash
   # From --workers 4 to --workers 2
   python submit.py --samples samples/ --workers 2
   ```

2. **Use smaller model:**
   ```bash
   python submit.py --samples samples/ --yolo-size s --workers 2
   ```

3. **Use CPU (slower but stable):**
   ```bash
   python submit.py --samples samples/ --cpu --workers 4
   ```

### Problem: Progress bars overlapping

**Issue:** Multiple progress bars when using parallel processing

**Status:** ✅ **Fixed automatically**
- Progress bars are disabled when `--workers > 1`
- You'll see periodic status messages instead

### Problem: Slower than expected

**Possible causes:**

1. **Too many workers:**
   ```bash
   # Reduce from 8 to 4
   python submit.py --samples samples/ --workers 4
   ```

2. **Disk I/O bottleneck:**
   - Store videos on SSD instead of HDD
   - Reduce workers if disk is slow

3. **CPU bottleneck:**
   - Video decoding uses CPU
   - Check CPU usage, may need to reduce workers

## 📈 Monitoring

### Check GPU Usage

```bash
# In another terminal, monitor GPU usage
watch -n 1 nvidia-smi
```

**What to look for:**
- GPU utilization: Should be near 100% with optimal workers
- Memory usage: Should be <90% (leave some buffer)
- Multiple processes: You'll see threads using GPU

### Expected Output

```
Using device: cuda:0

Scanning samples/ for video folders...
Found 10 video folders:
  - video_001
  - video_002
  ...

⚠️  Note: Using 4 workers with GPU. Make sure you have enough VRAM.
   If you encounter CUDA out of memory errors, reduce --workers or use --cpu

Processing 10 video(s) with 4 worker(s)...

============================================================
[1/10] Processing: video_001
============================================================
[video_001] Loading reference images from object_images/...
[video_001]   ✓ Found 3 reference images
[video_001] Creating detector...
[video_001] Encoding reference objects...
[video_001]   ✓ Encoding complete
[video_001] Processing video: drone_video.mp4
============================================================
[2/10] Processing: video_002
============================================================
...
```

## 🎓 Best Practices

1. **Start conservative:**
   ```bash
   # Test with 2 workers first
   python submit.py --samples test_samples/ --workers 2
   ```

2. **Monitor GPU memory:**
   ```bash
   # Watch GPU usage in another terminal
   watch -n 1 nvidia-smi
   ```

3. **Scale gradually:**
   - Start: `--workers 1`
   - If GPU has headroom: `--workers 2`
   - If still OK: `--workers 4`
   - Monitor memory and adjust

4. **Use with skip-existing:**
   ```bash
   # Safe to interrupt and resume
   python submit.py --samples samples/ --workers 4 --skip-existing
   ```

5. **Combine with other optimizations:**
   ```bash
   # Optimal settings
   python submit.py \
     --samples samples/ \
     --yolo-size s \
     --workers 4 \
     --skip-existing
   ```

## 🔍 Technical Details

### Thread Safety

- **PyTorch CUDA:** Thread-safe when using `torch.inference_mode()`
- **Model sharing:** All threads share the same model (no copying)
- **Print synchronization:** Uses `threading.Lock()` for clean output

### Why ThreadPoolExecutor?

**vs ProcessPoolExecutor:**
- ✅ Shares CUDA context (GPU memory efficient)
- ✅ Shares model weights (memory efficient)
- ✅ Faster startup (no process forking)
- ✅ Thread-safe with PyTorch
- ❌ Limited by GIL for CPU-bound tasks (but video processing is GPU-bound)

### Performance Bottlenecks

1. **GPU Inference:** Main bottleneck, scales well with workers
2. **Video Decoding:** CPU-bound, may limit scaling at high worker counts
3. **Disk I/O:** Can be bottleneck with slow storage

## 📝 Summary

| Aspect | Recommendation |
|--------|---------------|
| **Default usage** | `--workers 2` |
| **Small GPU (4-6GB)** | `--workers 1-2` |
| **Medium GPU (8-10GB)** | `--workers 2-4` |
| **Large GPU (12GB+)** | `--workers 4-6` |
| **CPU only** | `--workers 4-8` |
| **Safety** | Start with 1, increase gradually |

---

**Happy parallel processing! 🚀**

