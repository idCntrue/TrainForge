# 训练显存实测记录（2026-12-01）

创建训练页的「按本机显存推荐模型与 batch」依据这份实测数据。没有实测过的组合不会出现在推荐里。

## 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop，8.0 GB |
| 显卡驱动 / CUDA | CUDA 12.8（torch 报告） |
| torch | 2.11.0+cu128 |
| ultralytics | 8.4.95 |
| Python | 3.10.11 |
| 系统 | Windows 11 家庭中文版 10.0.26100 |
| AMP | 开启（ultralytics 默认） |
| 训练轮数 | 1 epoch |
| 数据集 | 合成数据，48 张 640×640 训练 / 16 张验证，2 类（矩形） |
| 测量方式 | `torch.cuda.max_memory_allocated()`，每个配置独立子进程，训练结束后读取 |

合成数据的标注数量随机（每图 1–4 个框）。显存主要由模型、优化器状态和激活决定，与标注内容关系很小，但真实数据集更长、更多 worker 时会有少量额外占用。

## 复现方法

1. 生成数据集（脚本见下，仅依赖 Pillow）：

```python
import random
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(r"<工作目录>\dataset")
random.seed(0)
for split, n in (("train", 48), ("val", 16)):
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        im = Image.new("RGB", (640, 640), (random.randint(30, 90),) * 3)
        d = ImageDraw.Draw(im)
        lines = []
        for _ in range(random.randint(1, 4)):
            cls = random.randint(0, 1)
            bw, bh = random.randint(80, 300), random.randint(80, 300)
            x0, y0 = random.randint(0, 640 - bw), random.randint(0, 640 - bh)
            d.rectangle([x0, y0, x0 + bw, y0 + bh], fill=(200, 60, 60) if cls == 0 else (60, 160, 220))
            lines.append(f"{cls} {(x0 + bw / 2) / 640:.6f} {(y0 + bh / 2) / 640:.6f} {bw / 640:.6f} {bh / 640:.6f}")
        im.save(root / "images" / split / f"{split}_{i:03d}.jpg", quality=90)
        (root / "labels" / split / f"{split}_{i:03d}.txt").write_text("\n".join(lines) + "\n")
(root / "data.yaml").write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: crack\n  1: scratch\n")
```

2. 每个配置单独跑一次（避免 OOM 污染后续配置）：

```python
import json, sys, torch
from ultralytics import YOLO
model, size, batch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
m = YOLO(model)
m.train(data=r"<工作目录>\dataset\data.yaml", epochs=1, imgsz=size, batch=batch,
        device=0, workers=0, project=r"<工作目录>\runs", name=f"{model}-{size}-{batch}",
        exist_ok=True, plots=False, val=False, verbose=False)
print(json.dumps({"model": model, "imgsz": size, "batch": batch,
                  "peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}))
```

分割模型需要多边形标注（`cls x1 y1 x2 y2 ...` 的 4 点矩形即可），其余命令相同。

## 结果（峰值显存，GB）

### 目标检测（detect）

| 模型 | 640, batch 8 | 640, batch 16 | 1280, batch 4 | 1280, batch 8 |
|---|---|---|---|---|
| yolo26n.pt | 1.18 | 2.25 | 2.45 | 4.79 |
| yolo26s.pt | 2.21 | 4.26 | 4.65 | 9.02 ⚠ |
| yolo11n.pt | 1.07 | 未测 | 未测 | 未测 |
| yolo11s.pt | 1.90 | 未测 | 未测 | 未测 |

⚠ yolo26s @1280 batch 8 的 9.02 GB 超过 8 GB 物理显存：Windows 驱动用共享内存兜底，训练能跑完但极慢，不能作为可用配置推荐。

### 实例分割（segment，640）

| 模型 | batch 8 |
|---|---|
| yolo26n-seg.pt | 1.56 |
| yolo26s-seg.pt | 2.78 |

## 解读与推荐规则

- 显存随输入尺寸近似按面积增长：640 → 1280 同一配置约 2 倍（n @batch 8：1.18 → 2.45；s @batch 8：2.21 → 4.65），batch 翻倍约增加一个「每张图」的固定开销（n：+0.13 GB/张；s：+0.26 GB/张）。
- 页面推荐规则（`frontend/src/pages/platform/training/trainingVramRecommendation.ts`）：
  1. 只在实测过的尺寸（640、1280）和实测过的 batch 里选，不插值、不外推。
  2. 预算为总显存的 65%，其余留给 CUDA 上下文、系统和其他程序。
  3. 先选能放进预算的最大模型（s 优先于 n，同规格选新世代），再选该模型下最大的 batch。
  4. 连最小配置都放不下时，给出最小的实测配置并标注「可能超出显存」。
- 8 GB 显卡的结论：640 输入推荐 yolo26s + batch 16（实测 4.26 GB）；1280 输入推荐 yolo26s + batch 4（实测 4.65 GB）或 yolo26n + batch 8（4.79 GB）。
- 这些数字来自一块 8 GB 笔记本显卡，换到其他容量只按「是否放得下」判断，不做容量换算；显存小于 1 GB 时任何实测配置都放不下。

## 未覆盖

- yolo26m/l/x、yolo11m/l/x 未测。
- 输入尺寸 768、960、1024、1536 等未测。
- 真实数据集上的长训练（多 epoch、cache、workers>0）未复测。
