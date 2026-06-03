"""
实验七 - FaceNet 算法测试脚本
==============================================
按文档要求：
  - 加载训练好的 FaceNet 模型
  - 提取测试图片的 128 维特征向量
  - 计算成对欧氏距离
  - 使用阈值判断两张图片是否属于同一人
  - 在 LFW 上评估识别准确率
==============================================
"""
import os
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras

from utils import (
    LFW_DATASET_PATH, IMG_SIZE_FACENET,
    list_person_folders, read_image_rgb, euclidean_distance
)

MODEL_PATH = "facenet_model.keras"


# ============================================================
# 特征提取
# ============================================================

def extract_embeddings(model, image_paths, verbose=True):
    """
    对一批图片提取 128 维 FaceNet Embedding。
    模型可能是单输出或 [embedding, classifier] 双输出。
    返回: (n_images, 128) 的 numpy 数组
    """
    embeddings = []
    for i, path in enumerate(image_paths):
        img = read_image_rgb(path)
        img_batch = np.expand_dims(img, axis=0)
        out = model(img_batch, training=False)
        # 双输出模型: 取第一个 (embedding)
        if isinstance(out, (list, tuple)):
            emb = out[0].numpy()[0]
        else:
            emb = out.numpy()[0]
        embeddings.append(emb)
        if verbose and (i + 1) % 100 == 0:
            print(f"  已处理 {i+1}/{len(image_paths)} 张图片")
    return np.array(embeddings)


# ============================================================
# 阈值搜索
# ============================================================

def find_best_threshold(distances, labels, n_steps=100):
    """
    搜索最佳距离阈值，使分类准确率最高。
    返回: best_threshold, best_accuracy, (thresholds, accuracies)
    """
    thresholds = np.linspace(0.3, 1.5, n_steps)
    best_acc = 0.0
    best_thresh = 0.5

    acc_list = []
    for thresh in thresholds:
        preds = (distances < thresh).astype(np.int32)
        acc = np.mean(preds == labels)
        acc_list.append(acc)
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh

    return best_thresh, best_acc, (thresholds, np.array(acc_list))


def evaluate_at_threshold(distances, labels, threshold, names=None):
    """
    在指定阈值下评估识别结果。
    """
    preds = distances < threshold
    correct = preds == labels.astype(bool)

    tp = np.sum((labels == 1) & correct)  # 正确识别为同一人
    tn = np.sum((labels == 0) & correct)  # 正确识别为不同人
    fp = np.sum((labels == 0) & ~correct) # 误识别为同一人
    fn = np.sum((labels == 1) & ~correct) # 误识别为不同人

    total = len(labels)
    accuracy = (tp + tn) / total

    print(f"\n  [阈值={threshold:.2f}] 评估结果 (共 {total} 对):")
    print(f"    准确率: {accuracy:.2%}")
    print(f"    真正例 (同一人→同一人): {tp}")
    print(f"    真负例 (不同人→不同人): {tn}")
    print(f"    假正例 (不同人→同一人): {fp}")
    print(f"    假负例 (同一人→不同人): {fn}")

    return accuracy, tp, tn, fp, fn


# ============================================================
# 测试 1：LFW 图片对测试
# ============================================================

def test1_lfw_pairs(model, n_pairs=300, random_seed=42):
    """
    从 LFW 中随机生成正/负样本对，测试 FaceNet 识别效果。
    """
    print("\n" + "=" * 60)
    print("FaceNet 测试 1：LFW 图片对识别测试")
    print("=" * 60)

    np.random.seed(random_seed)
    persons = list_person_folders(LFW_DATASET_PATH, min_images=2)
    print(f"  LFW 中 ≥2 张图片的人数: {len(persons)}")

    pairs = []
    half = n_pairs // 2

    # 正样本对
    persons_with_multi = [(n, imgs) for n, imgs in persons if len(imgs) >= 2]
    for _ in range(half):
        name, images = persons_with_multi[np.random.randint(len(persons_with_multi))]
        i, j = np.random.choice(len(images), 2, replace=False)
        pairs.append((images[i], images[j], 1))

    # 负样本对
    for _ in range(half):
        i, j = np.random.choice(len(persons), 2, replace=False)
        img1 = persons[i][1][np.random.randint(len(persons[i][1]))]
        img2 = persons[j][1][np.random.randint(len(persons[j][1]))]
        pairs.append((img1, img2, 0))

    np.random.shuffle(pairs)
    print(f"  生成 {len(pairs)} 个测试对 (正:{half} 负:{half})")

    # 提取 Embeddings
    print("\n[提取特征向量]")
    all_paths = set()
    for p1, p2, _ in pairs:
        all_paths.add(p1)
        all_paths.add(p2)

    t0 = time.time()
    emb_cache = {}
    all_paths_list = list(all_paths)
    all_embs = extract_embeddings(model, all_paths_list)
    for path, emb in zip(all_paths_list, all_embs):
        emb_cache[path] = emb
    embed_time = time.time() - t0
    print(f"  共提取 {len(emb_cache)} 张图片的特征向量, 耗时: {embed_time:.1f}s")

    # 计算距离
    distances = []
    labels = []
    for p1, p2, label in pairs:
        dist = euclidean_distance(emb_cache[p1], emb_cache[p2])
        distances.append(dist)
        labels.append(label)

    distances = np.array(distances)
    labels = np.array(labels)

    # 距离分布统计
    pos_dists = distances[labels == 1]
    neg_dists = distances[labels == 0]
    print(f"\n[距离分布]")
    print(f"  正样本对 (同一人) 距离: "
          f"mean={pos_dists.mean():.3f}, std={pos_dists.std():.3f}, "
          f"min={pos_dists.min():.3f}, max={pos_dists.max():.3f}")
    print(f"  负样本对 (不同人) 距离: "
          f"mean={neg_dists.mean():.3f}, std={neg_dists.std():.3f}, "
          f"min={neg_dists.min():.3f}, max={neg_dists.max():.3f}")

    # 搜索最佳阈值
    print(f"\n[阈值搜索]")
    best_thresh, best_acc, (thresholds, acc_curve) = find_best_threshold(distances, labels)
    evaluate_at_threshold(distances, labels, best_thresh)

    return best_acc, best_thresh, distances, labels


# ============================================================
# 测试 2：小规模人物识别
# ============================================================

def test2_person_identification(model, n_persons=10, n_test_each=2, random_seed=123):
    """
    选取 LFW 中的若干人，构建注册集和测试集，模拟实际人脸识别场景。
    """
    print("\n" + "=" * 60)
    print(f"FaceNet 测试 2：小规模人物识别 ({n_persons} 人)")
    print("=" * 60)

    np.random.seed(random_seed)
    persons = list_person_folders(LFW_DATASET_PATH, min_images=n_test_each + 1)

    if len(persons) < n_persons:
        print(f"  LFW 中仅有 {len(persons)} 人满足条件，使用全部")
        n_persons = len(persons)

    indices = np.random.choice(len(persons), n_persons, replace=False)
    selected = [persons[i] for i in indices]

    # 每人选 1 张作为注册（gallery），其余作为测试
    gallery_paths, gallery_labels = [], []
    test_paths, test_labels = [], []

    for name, images in selected:
        chosen = images[:n_test_each + 1]
        gallery_paths.append(chosen[0])
        gallery_labels.append(name)
        for p in chosen[1:]:
            test_paths.append(p)
            test_labels.append(name)

    print(f"  注册集: {len(gallery_paths)} 张")
    print(f"  测试集: {len(test_paths)} 张")

    # 提取 Embeddings
    print("\n[提取特征向量]")
    t0 = time.time()
    gallery_embs = extract_embeddings(model, gallery_paths, verbose=False)
    test_embs = extract_embeddings(model, test_paths, verbose=False)
    embed_time = time.time() - t0
    print(f"  耗时: {embed_time:.1f}s")

    # 最近邻识别
    print(f"\n[识别结果]")
    correct = 0
    for i, (test_emb, true_label) in enumerate(zip(test_embs, test_labels)):
        best_dist = float('inf')
        best_label = None
        for j, (gal_emb, gal_label) in enumerate(zip(gallery_embs, gallery_labels)):
            dist = euclidean_distance(test_emb, gal_emb)
            if dist < best_dist:
                best_dist = dist
                best_label = gal_label

        status = "OK" if best_label == true_label else "FAIL"
        test_person = os.path.basename(os.path.dirname(test_paths[i]))
        gal_person = os.path.basename(os.path.dirname(gallery_paths[
            gallery_labels.index(best_label)
        ])) if best_label in gallery_labels else "?"
        print(f"  {status} 测试: {test_person[:20]:<22} "
              f"→ 匹配: {gal_person[:20]:<22} "
              f"距离: {best_dist:.4f}")
        correct += (best_label == true_label)

    accuracy = correct / len(test_paths)
    print(f"\n准确率: {correct}/{len(test_paths)} = {accuracy:.2%}")
    print(f"耗时: {embed_time:.1f}s")

    return accuracy


# ============================================================
# 测试 3：不同阈值下的性能分析
# ============================================================

def test3_threshold_analysis(model):
    """
    分析不同阈值对识别结果的影响。
    """
    print("\n" + "=" * 60)
    print("FaceNet 测试 3：阈值分析")
    print("=" * 60)

    np.random.seed(999)
    persons = list_person_folders(LFW_DATASET_PATH, min_images=2)

    # 生成测试对
    pairs_pos, pairs_neg = [], []
    persons_multi = [(n, i) for n, i in persons if len(i) >= 2]

    for _ in range(150):
        name, images = persons_multi[np.random.randint(len(persons_multi))]
        i, j = np.random.choice(len(images), 2, replace=False)
        pairs_pos.append((images[i], images[j], 1))

    for _ in range(150):
        i, j = np.random.choice(len(persons), 2, replace=False)
        p1 = persons[i][1][np.random.randint(len(persons[i][1]))]
        p2 = persons[j][1][np.random.randint(len(persons[j][1]))]
        pairs_neg.append((p1, p2, 0))

    all_pairs = pairs_pos + pairs_neg
    np.random.shuffle(all_pairs)

    # 提取 Embeddings
    print("提取特征向量...")
    all_paths = set()
    for p1, p2, _ in all_pairs:
        all_paths.add(p1)
        all_paths.add(p2)

    emb_cache = {}
    all_paths_list = list(all_paths)
    all_embs = extract_embeddings(model, all_paths_list, verbose=False)
    for path, emb in zip(all_paths_list, all_embs):
        emb_cache[path] = emb

    # 计算距离
    distances = []
    labels = []
    for p1, p2, label in all_pairs:
        dist = euclidean_distance(emb_cache[p1], emb_cache[p2])
        distances.append(dist)
        labels.append(label)

    distances = np.array(distances)
    labels = np.array(labels)

    # 不同阈值评估
    print("\n[不同阈值评估]")
    print("-" * 70)
    print(f"{'阈值':<10}{'准确率':<12}{'TPR(同一人召回)':<18}{'TNR(不同人召回)':<18}")
    print("-" * 70)

    results = []
    for thresh in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        preds = (distances < thresh).astype(np.int32)
        acc = np.mean(preds == labels)
        tp = np.sum((labels == 1) & (preds == 1))
        fn = np.sum((labels == 1) & (preds == 0))
        tn = np.sum((labels == 0) & (preds == 0))
        fp = np.sum((labels == 0) & (preds == 1))
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
        results.append((thresh, acc, tpr, tnr))
        print(f"{thresh:<10.2f}{acc:<12.2%}{tpr:<18.2%}{tnr:<18.2%}")

    print("-" * 70)


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 60)
    print("实验七 - FaceNet 算法测试")
    print("=" * 60)

    # 加载模型
    print(f"\n加载模型: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件 {MODEL_PATH} 不存在!")
        print("请先运行 facenet_train.py 训练模型。")
        return

    # 导入自定义层以确保反序列化成功
    from facenet_train import L2Normalize
    model = keras.models.load_model(
        MODEL_PATH,
        custom_objects={'L2Normalize': L2Normalize},
        compile=False
    )
    print(f"模型加载成功, 输入尺寸: {model.input_shape}")

    # 测试 1：LFW 图片对
    acc1, thresh1, dists, labs = test1_lfw_pairs(model, n_pairs=300)

    # 测试 2：人物识别
    acc2 = test2_person_identification(model, n_persons=10)

    # 测试 3：阈值分析
    test3_threshold_analysis(model)

    print("\n" + "=" * 60)
    print("FaceNet 测试全部完成")
    print(f"  最佳 LFW 准确率: {acc1:.2%} (阈值={thresh1:.2f})")
    print(f"  人物识别准确率: {acc2:.2%}")
    print("=" * 60)


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    main()
