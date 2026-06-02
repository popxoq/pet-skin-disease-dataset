# 6类宠物皮肤病目标检测数据集

> 链接: https://pan.baidu.com/s/1KoTNsWEqy-qRmrVYv6SN1Q?pwd=8brd 提取码: 8brd

![效果图](https://i-blog.csdnimg.cn/direct/09f205e2fe50402ba8420510ed944282.png)

## 数据集概述

该数据集覆盖六类常见宠物皮肤病，共 **3000张高质量标注图片**，采用标准 YOLO 目标检测标注格式，可直接用于深度学习模型训练。

### 主要特征

- **数据规模**：3000张高质量图像
- **标注格式**：YOLO 标准标注
- **病变类别**：6类常见宠物皮肤病
- **数据划分**：训练集 / 验证集 / 测试集

### 类别信息

| 类别名称 | 中文说明 |
|---------|---------|
| bacterial-dermatosis | 细菌性皮肤病 |
| demodicosis | 蠕形螨病 |
| flea-allergy | 跳蚤过敏性皮炎 |
| fungal-infection | 真菌性感染 |
| inflammatory-dermatitis | 炎症性皮炎 |
| scabies | 疥疮 |

### 数据集结构

```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 训练示例（YOLOv8）

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(data="dataset.yaml", epochs=100, imgsz=640, batch=16)
```

### 适用场景

1. **宠物医院辅助诊断**：自动识别皮肤病类型，快速定位病变区域
2. **家庭宠物健康监测**：手机拍照检测宠物皮肤健康状况
3. **宠物繁育场管理**：皮肤病自动检测与传播监控
4. **宠物医疗AI研究**：医学图像识别、深度学习算法研究
