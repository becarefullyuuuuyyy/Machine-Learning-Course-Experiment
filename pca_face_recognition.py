"""
实验七 - 特征脸算法（PCA）人脸识别
==============================================
按文档要求实现以下测试：
  测试1：小规模测试 —— 5人×5图，4训练/1测试，k=10
  测试2：PCA 参数对比 —— k=10, 20, 30, 50 的准确率和运行时间对比
  测试3：详细识别结果记录
==============================================
"""
import os
import time
import numpy as np
import cv2
from utils import (
    LFW_DATASET_PATH, IMG_SIZE_PCA,
    list_person_folders, load_lfw_subset,
    read_image_gray, images_to_matrix,
    euclidean_distance, pairwise_distances,
    classify_by_nearest, evaluate_model
)


# ============================================================
# PCA 特征提取函数
# ============================================================

def pca_fit(data_mat):
    """
    对数据矩阵进行 PCA 分析。
    参数:
        data_mat: (n_pixels, n_images) 的 float32 矩阵，每列是一张展平的人脸
    返回:
        mean_face: 平均脸向量 (n_pixels,)
        eigenvectors: 特征向量矩阵 (n_pixels, n_images) 按特征值降序排列
        eigenvalues: 特征值数组 (n_images,) 降序
        projected: 投影坐标 (n_images, n_images)
    """
    n_pixels, n_images = data_mat.shape
    print(f"  PCA: {n_pixels} 维特征, {n_images} 个样本")

    # Step 1: 计算平均脸
    mean_face = np.mean(data_mat, axis=1)

    # Step 2: 数据中心化（每列减去均值）
    centered = data_mat - mean_face.reshape(-1, 1)  # (n_pixels, n_images)

    # Step 3: 协方差矩阵
    # 当 n_pixels >> n_images 时，使用技巧：计算 X^T X 而非 X X^T
    # X^T X 尺寸为 (n_images, n_images)，远小于 (n_pixels, n_pixels)
    cov_mini = np.dot(centered.T, centered) / n_images  # (n_images, n_images)

    # Step 4: 特征分解
    eigenvalues, eigenvectors_mini = np.linalg.eigh(cov_mini)

    # eigh 返回升序，翻转为降序
    eigenvalues = eigenvalues[::-1]
    eigenvectors_mini = eigenvectors_mini[:, ::-1]

    # 恢复原始空间的特征向量: U = X @ V_mini
    # 并做归一化使其成为单位向量
    eigenvectors = np.dot(centered, eigenvectors_mini)

    # 归一化每个特征向量
    for i in range(eigenvectors.shape[1]):
        norm = np.linalg.norm(eigenvectors[:, i])
        if norm > 1e-10:
            eigenvectors[:, i] /= norm

    # Step 5: 投影到 PCA 空间
    projected = np.dot(eigenvectors.T, centered)  # (n_images, n_images)

    return mean_face, eigenvectors, eigenvalues, projected


def pca_project(images, mean_face, eigenvectors, k):
    """
    将新图片投影到 PCA 子空间。
    参数:
        images: (n_pixels, n_images) 的数据矩阵
        mean_face: 平均脸
        eigenvectors: 特征向量矩阵 (n_pixels, n_components)
        k: 保留的主成分个数
    返回:
        (k, n_images) 的投影坐标
    """
    centered = images - mean_face.reshape(-1, 1)
    return np.dot(eigenvectors[:, :k].T, centered)


# ============================================================
# 测试 1：小规模测试
# ============================================================

def test1_small_scale():
    """
    测试 1：特征脸算法小规模测试
    选取 LFW 中 5 个人，每人 5 张图片（4训练+1测试），k=10
    """
    print("\n" + "=" * 60)
    print("测试 1：特征脸算法小规模测试 (5人×5图, k=10)")
    print("=" * 60)

    train_paths, train_labels, test_paths, test_labels, person_names = \
        load_lfw_subset(n_persons=5, n_images_per_person=5, random_seed=42)

    # 转换为数据矩阵
    print("[预处理] 读取并转换训练图片...")
    train_mat = images_to_matrix(train_paths, IMG_SIZE_PCA)
    print("[预处理] 读取并转换测试图片...")
    test_mat = images_to_matrix(test_paths, IMG_SIZE_PCA)

    # PCA 降维
    k = 10
    print(f"\n[PCA] 开始 PCA 降维 (k={k})...")
    mean_face, eigenvectors, eigenvalues, train_proj = pca_fit(train_mat)

    # 投影测试图片
    test_proj = pca_project(test_mat, mean_face, eigenvectors, k)
    # 投影训练图片（取前 k 个主成分）
    train_proj_k = train_proj[:k, :]  # (k, n_train)

    # 分类识别
    print(f"\n[识别结果]")
    correct = 0
    for i, (path, true_label) in enumerate(zip(test_paths, test_labels)):
        test_vec = test_proj[:, i]  # (k,)
        pred_label, min_dist, all_dists = classify_by_nearest(
            test_vec, train_proj_k, train_labels
        )
        if pred_label == true_label:
            correct += 1
            status = "OK"
        else:
            status = "FAIL"
        person = os.path.basename(os.path.dirname(path))
        print(f"  {status} 测试: {person} | 预测: {pred_label} | 最小距离: {min_dist:.4f}")

    accuracy = correct / len(test_paths)
    print(f"\n准确率: {correct}/{len(test_paths)} = {accuracy:.2%}")
    return accuracy


# ============================================================
# 测试 2：PCA 参数对比测试
# ============================================================

def test2_k_comparison():
    """
    测试 2：PCA 参数对比测试
    固定数据集，设置不同 k 值 (10, 20, 30, 50) 对比准确率和运行时间
    """
    print("\n" + "=" * 60)
    print("测试 2：PCA 参数对比测试 (k=10, 20, 30, 50)")
    print("=" * 60)

    # 使用更多数据使对比更有意义
    train_paths, train_labels, test_paths, test_labels, person_names = \
        load_lfw_subset(n_persons=8, n_images_per_person=6, random_seed=123)

    print("[预处理] 读取图片...")
    train_mat = images_to_matrix(train_paths, IMG_SIZE_PCA)
    test_mat = images_to_matrix(test_paths, IMG_SIZE_PCA)

    # 一次性 PCA 拟合
    print("\n[PCA] 拟合 PCA 模型...")
    t0 = time.time()
    mean_face, eigenvectors, eigenvalues, train_proj_all = pca_fit(train_mat)
    pca_fit_time = time.time() - t0

    k_values = [10, 20, 30, 50]
    results = []

    for k in k_values:
        if k > eigenvectors.shape[1]:
            print(f"  跳过 k={k}（超过最大主成分数 {eigenvectors.shape[1]}）")
            continue

        print(f"\n--- k={k} ---")
        t0 = time.time()

        # 投影
        train_proj = train_proj_all[:k, :]
        test_proj = pca_project(test_mat, mean_face, eigenvectors, k)

        # 评估
        accuracy, detail, eval_time = evaluate_model(
            test_proj, test_labels, train_proj, train_labels
        )
        total_time = pca_fit_time + eval_time

        results.append({
            'k': k,
            'accuracy': accuracy,
            'pca_time': pca_fit_time,
            'eval_time': eval_time,
            'total_time': total_time
        })

        print(f"  准确率: {accuracy:.2%}")
        print(f"  PCA 拟合耗时: {pca_fit_time:.3f}s")
        print(f"  识别耗时: {eval_time:.3f}s")
        print(f"  总耗时: {total_time:.3f}s")

    # 汇总表格
    print("\n" + "-" * 70)
    print(f"{'k值':<8}{'准确率':<12}{'PCA拟合(s)':<14}{'识别(s)':<12}{'总耗时(s)':<12}")
    print("-" * 70)
    for r in results:
        print(f"{r['k']:<8}{r['accuracy']:.2%}       {r['pca_time']:<14.3f}{r['eval_time']:<12.3f}{r['total_time']:<12.3f}")
    print("-" * 70)

    return results


# ============================================================
# 测试 3：特征脸可视化与完整评估
# ============================================================

def test3_visualization():
    """
    测试 3：展示特征脸、平均脸，并做完整评估
    """
    print("\n" + "=" * 60)
    print("测试 3：特征脸可视化与完整评估")
    print("=" * 60)

    # 选取更多人做分析
    np.random.seed(456)
    persons = list_person_folders(LFW_DATASET_PATH, min_images=4)

    # 选前 10 个有 ≥4 张图片的人
    if len(persons) > 10:
        indices = np.random.choice(len(persons), 10, replace=False)
        persons = [persons[i] for i in indices]

    train_paths, train_labels = [], []
    test_paths, test_labels = [], []

    for name, images in persons:
        imgs = images[:4]
        for j, img_path in enumerate(imgs):
            if j == 3:
                test_paths.append(img_path)
                test_labels.append(name)
            else:
                train_paths.append(img_path)
                train_labels.append(name)

    print(f"  训练: {len(train_paths)} 张, 测试: {len(test_paths)} 张")
    print("[预处理] 读取图片...")
    train_mat = images_to_matrix(train_paths, IMG_SIZE_PCA)
    test_mat = images_to_matrix(test_paths, IMG_SIZE_PCA)

    print("[PCA] 拟合...")
    mean_face, eigenvectors, eigenvalues, train_proj_all = pca_fit(train_mat)

    # 保存平均脸
    mean_face_img = (mean_face.reshape(IMG_SIZE_PCA) * 255).astype(np.uint8)
    cv2.imwrite("mean_face.jpg", mean_face_img)
    print("  平均脸已保存为 mean_face.jpg")

    # 保存前 5 个特征脸
    for i in range(min(5, eigenvectors.shape[1])):
        ef = eigenvectors[:, i]
        ef_min, ef_max = ef.min(), ef.max()
        ef_norm = ((ef - ef_min) / (ef_max - ef_min + 1e-10) * 255).astype(np.uint8)
        ef_img = ef_norm.reshape(IMG_SIZE_PCA)
        cv2.imwrite(f"eigenface_{i+1}.jpg", ef_img)
    print("  前5个特征脸已保存为 eigenface_1~5.jpg")

    # 不同 k 值测试
    print("\n[评估] 不同 k 值:")
    print("-" * 60)
    print(f"{'k':<8}{'准确率':<12}{'总耗时(s)':<14}")
    print("-" * 60)

    for k in [10, 20, 30, 40, 50]:
        if k > eigenvectors.shape[1]:
            continue
        t0 = time.time()
        train_proj = train_proj_all[:k, :]
        test_proj = pca_project(test_mat, mean_face, eigenvectors, k)
        accuracy, _, _ = evaluate_model(test_proj, test_labels, train_proj, train_labels)
        elapsed = time.time() - t0
        print(f"{k:<8}{accuracy:.2%}       {elapsed:<14.3f}")

    print("-" * 60)

    # 特征值分布
    cumsum = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    print(f"\n[特征值贡献]")
    for k in [10, 20, 30, 50, 100]:
        if k <= len(cumsum):
            print(f"  前 {k} 个特征值累计贡献率: {cumsum[k-1]:.2%}")
        else:
            print(f"  前 {k} 个特征值累计贡献率: {cumsum[-1]:.2%} (已达最大)")

    return eigenvectors.shape[1]


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 60)
    print("实验七 - 特征脸算法（PCA）人脸识别")
    print("=" * 60)

    # 测试 1
    test1_small_scale()

    # 测试 2
    test2_k_comparison()

    # 测试 3
    test3_visualization()

    print("\n" + "=" * 60)
    print("PCA 特征脸算法测试全部完成")
    print("=" * 60)


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    main()
