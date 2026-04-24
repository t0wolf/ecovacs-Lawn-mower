# ResNet 草坪图片预筛模型

这套脚手架用于训练一个云端轻量预筛分类器，目标是把割草机上传的大量图片先分成 3 类：

- `healthy`: 正常草坪
- `suspicious`: 疑似病害/异常草坪
- `unusable`: 模糊、非草坪、曝光异常、遮挡严重等无效图

训练完成后，推荐用 `suspicious` 概率对图片排序，只把 top-k 或超过阈值的图片送给大模型。

## 目录约定

```text
data/resnet_prescreen/
  train/
    healthy/
    suspicious/
    unusable/
  val/
    healthy/
    suspicious/
    unusable/
  test/
    healthy/
    suspicious/
    unusable/
```

## 快速开始

1. 安装依赖

```bash
pip install -r requirements-resnet.txt
```

2. 准备数据

- 把健康草坪图放到 `healthy/`
- 把病害或明显异常草坪图放到 `suspicious/`
- 把废图放到 `unusable/`

3. 训练

```bash
python3 scripts/train_resnet.py \
  --data-dir data/resnet_prescreen \
  --output-dir runs/resnet18_prescreen \
  --model resnet18 \
  --epochs 15 \
  --batch-size 32
```

4. 单图推理

```bash
python3 scripts/infer_resnet.py \
  --checkpoint runs/resnet18_prescreen/best.pt \
  --input /absolute/path/to/image.jpg
```

5. 批量推理并按 `suspicious` 排序

```bash
python3 scripts/infer_resnet.py \
  --checkpoint runs/resnet18_prescreen/best.pt \
  --input brown_patch_褐斑病 \
  --top-k 10
```

## 训练建议

- 第一版先用 `resnet18`
- 输入尺寸用 `224x224`
- 先保证 `suspicious` 召回率，不要过早追求总准确率
- 如果类别不均衡，优先补数据，其次再考虑加权 loss

## 如何利用你当前目录里的图片

当前已有这些病害目录，可先作为 `suspicious` 的种子数据来源：

- `brown_patch_褐斑病`
- `dollar_spot_币斑病`
- `pythium_blight_腐霉枯萎病`
- `red_thread_红丝病`
- `rust_锈病`

还有健康草坪目录：

- `healthy_non_disease_健康或非病害`

可以先运行下面的脚本，把现有图片按比例复制到 `train/val/test`，快速得到一版 baseline 数据集：

```bash
python3 scripts/bootstrap_prescreen_dataset.py \
  --project-root . \
  --output-dir data/resnet_prescreen
```

这个脚本只会帮你自动填充：

- `healthy` <- `healthy_non_disease_健康或非病害`
- `suspicious` <- 五类病害目录合并

`unusable` 仍建议你手工补充一批真实废图。
