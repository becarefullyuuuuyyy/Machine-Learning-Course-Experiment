# 人脸识别实验 — PCA 特征脸 & FaceNet

大学实验七，实现两种人脸识别算法：传统 PCA 特征脸和深度学习 FaceNet（MobileNetV1 + Triplet Loss）。

## 项目结构

```
├── utils.py                  # 公共工具（数据读取、图像预处理、距离计算）
├── pca_face_recognition.py   # PCA 特征脸算法（3 组测试）
├── facenet_train.py          # FaceNet 训练脚本
├── facenet_test.py           # FaceNet 测试脚本（3 组测试）
├── diagnose.py               # 快速诊断脚本（训练问题定位）
├── datasets/datasets/        # CASIA-WebFace 训练集
├── lfw/lfw/                  # LFW 测试集
└── facenet_model.keras       # 训练好的 FaceNet 模型
```

## 环境

- Python 3.13
- TensorFlow 2.x + Keras
- OpenCV, NumPy, scikit-learn

## 算法

### PCA 特征脸

将人脸图像投影到低维 PCA 子空间，使用最近邻分类。使用 XᵀX 技巧降低高维数据的特征分解计算量。

### FaceNet

- **主干网络**: MobileNetV1 (alpha=0.5, ImageNet 预训练)
- **Embedding**: 128 维 L2 归一化特征向量
- **损失函数**: Triplet Loss (Batch-Hard Mining) + 分类辅助 Loss
- **训练策略**: Adam + 余弦学习率衰减, 梯度裁剪

## 运行

```bash
# PCA 特征脸测试
python pca_face_recognition.py

# FaceNet 训练
python facenet_train.py

# FaceNet 测试
python facenet_test.py

# 训练问题诊断
python diagnose.py
```

## 关键参数

| 参数 | 值 | 说明 |
|------|----|------|
| 训练人数 | 120 | CASIA-WebFace 子集 |
| 训练轮数 | 40 | ~47 分钟 |
| 批次大小 | 32 | P=8 人 × K=4 图 |
| Embedding 维度 | 128 | L2 归一化 |
| Margin | 0.5 | Triplet Loss 间隔 |
| 学习率 | 5e-4 → 5e-6 | 余弦衰减 |
| 分类 Loss 权重 | 0.1 | 防止 Embedding 坍塌 |

## 关于 Embedding 坍塌

纯 Triplet Loss 在训练人数较多时容易陷入坍塌：所有特征向量收敛到同一点，Loss 恒为 margin，梯度消失。本项目的解决方案是添加分类辅助 Loss，通过交叉熵强制不同身份产生不同嵌入向量。

详见 `实验报告.txt` 第九节"心得体会"中的完整调试过程。
