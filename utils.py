"""
实验七 人脸识别 - 公共工具模块
包含：数据读取、图像预处理、距离计算、评估函数
"""
import os
import time
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# ============================================================
# 路径配置 — 根据本机目录结构修改
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASIA_DATASET_PATH = os.path.join(BASE_DIR, "datasets", "datasets")
LFW_DATASET_PATH = os.path.join(BASE_DIR, "lfw", "lfw")

# 图像统一尺寸
IMG_SIZE_PCA = (100, 100)        # PCA 用灰度图尺寸
IMG_SIZE_FACENET = (112, 112)    # FaceNet 输入尺寸


# ============================================================
# 数据读取函数
# ============================================================

def list_person_folders(root_path, min_images=1):
    """
    遍历数据集文件夹，返回 (人物文件夹名, [图片路径列表])。
    按文档要求，同一人物的图片放在同一文件夹下。
    """
    persons = []
    for folder_name in sorted(os.listdir(root_path)):
        folder_path = os.path.join(root_path, folder_name)
        if not os.path.isdir(folder_path):
            continue
        images = [
            os.path.join(folder_path, f)
            for f in sorted(os.listdir(folder_path))
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        if len(images) >= min_images:
            persons.append((folder_name, images))
    return persons


def load_lfw_subset(n_persons=5, n_images_per_person=5, random_seed=42):
    """
    从 LFW 中选取 n_persons 个人，每人至少 n_images_per_person 张图片。
    按文档要求：每人 4 张训练 + 1 张测试。
    返回: train_data, train_labels, test_data, test_labels, person_names
    """
    np.random.seed(random_seed)
    persons = list_person_folders(LFW_DATASET_PATH, min_images=n_images_per_person)

    if len(persons) < n_persons:
        raise ValueError(f"LFW 中只有 {len(persons)} 人拥有 ≥{n_images_per_person} 张图片，"
                         f"无法满足 {n_persons} 人的要求")

    # 随机选取 n_persons 个人
    indices = np.random.choice(len(persons), n_persons, replace=False)
    selected = [persons[i] for i in indices]

    train_paths, train_labels = [], []
    test_paths, test_labels = [], []

    for name, images in selected:
        imgs = images[:n_images_per_person]
        for j, img_path in enumerate(imgs):
            if j == n_images_per_person - 1:  # 最后一张作为测试
                test_paths.append(img_path)
                test_labels.append(name)
            else:
                train_paths.append(img_path)
                train_labels.append(name)

    print(f"[数据加载] 从 LFW 选取 {n_persons} 人，每人 {n_images_per_person} 张图片")
    print(f"  训练集: {len(train_paths)} 张, 测试集: {len(test_paths)} 张")
    return train_paths, train_labels, test_paths, test_labels, [p[0] for p in selected]


def load_casia_data(max_persons=None, test_suffix="010.jpg"):
    """
    加载 CASIA-WebFace 数据集。
    - max_persons: 限制人数（None 为全部）
    - test_suffix: 测试图片后缀，默认 "010.jpg"（按文档要求）
    返回: train_paths, train_labels, test_paths, test_labels
    """
    persons = list_person_folders(CASIA_DATASET_PATH, min_images=2)

    if max_persons is not None and len(persons) > max_persons:
        np.random.seed(42)
        indices = np.random.choice(len(persons), max_persons, replace=False)
        persons = [persons[i] for i in indices]

    train_paths, train_labels = [], []
    test_paths, test_labels = [], []

    for name, images in persons:
        for img_path in images:
            if img_path.endswith(test_suffix) or os.path.basename(img_path) == test_suffix:
                test_paths.append(img_path)
                test_labels.append(name)
            else:
                train_paths.append(img_path)
                train_labels.append(name)

    print(f"[数据加载] CASIA-WebFace: {len(persons)} 人")
    print(f"  训练集: {len(train_paths)} 张, 测试集: {len(test_paths)} 张")
    return train_paths, train_labels, test_paths, test_labels


# ============================================================
# 图像读取与格式转换函数
# ============================================================

def _imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """
    OpenCV imread 在 Windows 上不支持中文/Unicode 路径。
    使用 np.fromfile + imdecode 替代。
    """
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return img


def read_image_gray(path, size=IMG_SIZE_PCA):
    """
    读取图片并转换为灰度图，统一尺寸。
    用于 PCA 特征脸算法。
    返回: 归一化到 [0,1] 的 float32 数组 (height, width)
    """
    img = _imread_unicode(path, cv2.IMREAD_GRAYSCALE)
    gray = cv2.resize(img, size)
    return gray.astype(np.float32) / 255.0


def read_image_rgb(path, size=IMG_SIZE_FACENET):
    """
    读取图片并转换为 RGB，统一尺寸，归一化到 [-1, 1]。
    用于 FaceNet 算法。
    返回: float32 数组 (height, width, 3)
    """
    img = _imread_unicode(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size)
    return (img.astype(np.float32) - 127.5) / 127.5


def images_to_matrix(image_paths, size=IMG_SIZE_PCA):
    """
    将一组图片读取为数据矩阵。
    每列对应一张展开为向量的人脸图片。
    返回: (n_pixels, n_images) 的 float32 矩阵, 以及标签列表
    """
    n_images = len(image_paths)
    first = read_image_gray(image_paths[0], size)
    n_pixels = first.size
    data_mat = np.zeros((n_pixels, n_images), dtype=np.float32)
    data_mat[:, 0] = first.ravel()

    for i, path in enumerate(image_paths[1:], 1):
        img = read_image_gray(path, size)
        data_mat[:, i] = img.ravel()

    return data_mat


# ============================================================
# 欧氏距离计算函数
# ============================================================

def euclidean_distance(a, b):
    """计算两个向量之间的欧氏距离。"""
    return np.sqrt(np.sum(np.square(a - b)))


def pairwise_distances(X, Y):
    """
    计算两组向量之间的成对欧氏距离。
    X: (d, m), Y: (d, n) → 返回 (m, n)
    """
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x^T y
    X_norm = np.sum(X ** 2, axis=0).reshape(-1, 1)  # (m, 1)
    Y_norm = np.sum(Y ** 2, axis=0).reshape(1, -1)  # (1, n)
    dists = X_norm + Y_norm - 2 * np.dot(X.T, Y)
    dists = np.maximum(dists, 0)  # 防止浮点误差导致的负值
    return np.sqrt(dists)


# ============================================================
# 识别判定函数
# ============================================================

def classify_by_nearest(test_feat, train_feats, train_labels):
    """
    最近邻分类：找到训练集中距离测试特征最近的样本。
    返回: 预测标签, 最小距离, 所有距离
    """
    distances = np.array([euclidean_distance(test_feat, t) for t in train_feats.T])
    min_idx = np.argmin(distances)
    return train_labels[min_idx], distances[min_idx], distances


def classify_by_threshold(emb1, emb2, threshold=0.8):
    """
    阈值判定：两个 Embedding 的欧氏距离小于阈值则判定为同一人。
    返回: 是否为同一人, 距离
    """
    dist = euclidean_distance(emb1, emb2)
    return dist < threshold, dist


# ============================================================
# 评估工具
# ============================================================

def evaluate_model(test_feats, test_labels, train_feats, train_labels):
    """
    最近邻评估：对每个测试样本，找最近训练样本。
    返回: 准确率, 每个测试样本的结果 [(真实标签, 预测标签, 距离), ...]
    """
    correct = 0
    results = []
    start = time.time()

    for i in range(test_feats.shape[1]):
        pred_label, min_dist, _ = classify_by_nearest(
            test_feats[:, i], train_feats, train_labels
        )
        correct += (pred_label == test_labels[i])
        results.append((test_labels[i], pred_label, min_dist))

    elapsed = time.time() - start
    accuracy = correct / test_feats.shape[1]
    return accuracy, results, elapsed
