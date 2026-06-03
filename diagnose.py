"""
FaceNet 快速诊断脚本
在 5 分钟内诊断训练问题，无需等待完整训练。
检查: 数据质量、embedding 分布、loss 行为、梯度流动
"""
import os, sys, io, time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from utils import (
    CASIA_DATASET_PATH, IMG_SIZE_FACENET,
    list_person_folders, read_image_rgb, euclidean_distance
)

# ---- 配置 ----
N_PERSONS = 20          # 只用 20 人快速测试
IMAGES_PER = 4          # 每人 4 张
BATCH_SIZE = 16         # P=4, K=4
P, K = 4, 4
EMBEDDING_DIM = 128
MARGIN = 0.5
N_QUICK_STEPS = 50      # 快速训练步数

# ---- 复用训练脚本中的代码 ----
from facenet_train import build_facenet, batch_hard_triplet_loss, L2Normalize


def load_small_dataset():
    """加载小规模数据集用于快速诊断"""
    persons = list_person_folders(CASIA_DATASET_PATH, min_images=IMAGES_PER)
    np.random.seed(42)
    idx = np.random.choice(len(persons), N_PERSONS, replace=False)
    selected = [persons[i] for i in idx]

    paths, labels = [], []
    for name, images in selected:
        for img_path in images[:IMAGES_PER]:
            if os.path.basename(img_path) == "010.jpg":
                continue
            paths.append(img_path)
            labels.append(name)
    return paths, labels


def make_batch(paths, labels):
    """生成一个 P×K 结构的批次"""
    label_to_idx = {}
    for i, l in enumerate(labels):
        label_to_idx.setdefault(l, []).append(i)
    valid_labels = [l for l, idxs in label_to_idx.items() if len(idxs) >= K]

    batch_idx = []
    chosen_labels = np.random.choice(valid_labels, P, replace=False)
    for lab in chosen_labels:
        chosen = np.random.choice(label_to_idx[lab], K, replace=False)
        batch_idx.extend(chosen)

    batch_imgs = np.zeros((BATCH_SIZE,) + IMG_SIZE_FACENET + (3,), dtype=np.float32)
    for j, idx in enumerate(batch_idx):
        batch_imgs[j] = read_image_rgb(paths[idx])

    str_labels = [labels[idx] for idx in batch_idx]
    uniq = sorted(set(str_labels))
    label_map = {l: i for i, l in enumerate(uniq)}
    batch_labels = np.array([label_map[l] for l in str_labels], dtype=np.int32)

    return batch_imgs, batch_labels, str_labels


def diagnose():
    print("=" * 65)
    print("FaceNet 快速诊断")
    print("=" * 65)

    # ================================================================
    # 1. 数据质量检查
    # ================================================================
    print("\n[1/6] 数据质量检查...")
    paths, labels = load_small_dataset()
    print(f"  加载 {len(paths)} 张图片, {len(set(labels))} 个人")

    imgs_batch, lbls_batch, str_labels = make_batch(paths, labels)
    print(f"  批次: {imgs_batch.shape}, 标签范围: {lbls_batch.min()}-{lbls_batch.max()}")
    print(f"  像素值范围: [{imgs_batch.min():.3f}, {imgs_batch.max():.3f}]")

    # 检查同一人的图片是否有足够差异
    for lab in range(P):
        mask = lbls_batch == lab
        person_imgs = imgs_batch[mask]
        if len(person_imgs) >= 2:
            diff = np.mean(np.abs(person_imgs[0] - person_imgs[1]))
            # str_labels 是 Python list, 用 np.where 取索引
            name_idx = np.where(mask)[0][0]
            print(f"  人{lab} ({str_labels[name_idx]}): "
                  f"同人图片平均差异 = {diff:.4f}")

    # ================================================================
    # 2. 模型构建 & 初始 Embedding 分析
    # ================================================================
    print("\n[2/6] 构建模型 & 初始 Embedding 分析...")
    model = build_facenet()
    print(f"  参数量: {model.count_params():,}")

    # 获取初始 embedding
    emb = model(imgs_batch, training=False).numpy()
    print(f"  Embedding shape: {emb.shape}")
    print(f"  Embedding 范数: min={np.linalg.norm(emb, axis=1).min():.4f}, "
          f"max={np.linalg.norm(emb, axis=1).max():.4f}, "
          f"mean={np.linalg.norm(emb, axis=1).mean():.4f}")

    # 检查 embedding 是否全都相同 (collapse)
    emb_std = np.std(emb, axis=0)  # 每个维度的标准差
    print(f"  各维度标准差: min={emb_std.min():.6f}, max={emb_std.max():.4f}, "
          f"mean={emb_std.mean():.4f}")

    zero_dims = np.sum(emb_std < 1e-6)
    if zero_dims > 0:
        print(f"  ⚠ 警告: {zero_dims}/{EMBEDDING_DIM} 个维度方差接近0 (collapse!)")
    else:
        print(f"  ✓ 所有 {EMBEDDING_DIM} 个维度均有变化")

    # 成对距离分析
    pairwise = np.zeros((BATCH_SIZE, BATCH_SIZE))
    for i in range(BATCH_SIZE):
        for j in range(BATCH_SIZE):
            pairwise[i, j] = euclidean_distance(emb[i], emb[j])

    same_mask = lbls_batch[:, None] == lbls_batch[None, :]
    np.fill_diagonal(same_mask, False)
    diff_mask = ~(lbls_batch[:, None] == lbls_batch[None, :])

    same_dists = pairwise[same_mask]
    diff_dists = pairwise[diff_mask]

    print(f"\n  [初始距离分布]")
    print(f"  同人距离: mean={same_dists.mean():.4f}, std={same_dists.std():.4f}, "
          f"min={same_dists.min():.4f}, max={same_dists.max():.4f}")
    print(f"  异人距离: mean={diff_dists.mean():.4f}, std={diff_dists.std():.4f}, "
          f"min={diff_dists.min():.4f}, max={diff_dists.max():.4f}")

    separation = diff_dists.mean() - same_dists.mean()
    print(f"  分离度 (异人-同人): {separation:.4f} (应 > 0.1)")

    if separation < 0.05:
        print(f"  ⚠ 严重问题: 同人和异人距离几乎相同, 模型无法区分!")
    elif separation < 0.2:
        print(f"  ⚠ 分离度偏低, 但仍有优化空间")
    else:
        print(f"  ✓ 初始embedding已具有一定区分能力")

    # ================================================================
    # 3. Triplet Loss 详细分析
    # ================================================================
    print("\n[3/6] Triplet Loss 详细分析...")
    emb_tf = tf.constant(emb)
    lbl_tf = tf.constant(lbls_batch)

    loss_val = batch_hard_triplet_loss(emb_tf, lbl_tf, MARGIN).numpy()

    # 手动计算 d_pos, d_neg
    pairwise_tf = 2.0 - 2.0 * tf.matmul(emb_tf, emb_tf, transpose_b=True)
    pairwise_tf = tf.linalg.set_diag(pairwise_tf, tf.zeros(BATCH_SIZE))

    labels_eq = tf.equal(tf.expand_dims(lbl_tf, 0), tf.expand_dims(lbl_tf, 1))
    mask_pos = tf.cast(labels_eq, tf.float32)
    mask_pos = tf.linalg.set_diag(mask_pos, tf.zeros(BATCH_SIZE))
    mask_neg = tf.cast(tf.logical_not(labels_eq), tf.float32)

    d_pos = tf.reduce_max(
        pairwise_tf * mask_pos + (1.0 - mask_pos) * (-1e9), axis=1
    ).numpy()
    d_neg = tf.reduce_min(
        pairwise_tf * mask_neg + (1.0 - mask_neg) * 1e9, axis=1
    ).numpy()

    per_triplet = d_pos - d_neg + MARGIN
    print(f"  Loss: {loss_val:.4f}")
    print(f"  d_pos (hardest): mean={d_pos.mean():.4f}, std={d_pos.std():.4f}")
    print(f"  d_neg (hardest): mean={d_neg.mean():.4f}, std={d_neg.std():.4f}")
    print(f"  d_pos - d_neg + margin: mean={per_triplet.mean():.4f}, "
          f"min={per_triplet.min():.4f}, max={per_triplet.max():.4f}")

    n_positive = np.sum(per_triplet > 0)
    n_zero = np.sum(per_triplet <= 0)
    print(f"  有效 triplet (loss>0): {n_positive}/{BATCH_SIZE}")
    print(f"  无效 triplet (loss=0): {n_zero}/{BATCH_SIZE}")

    if n_zero == BATCH_SIZE:
        print(f"  ⚠ 严重: 所有 triplet 均已满足 (loss=0), 梯度为零!")
    elif n_positive < BATCH_SIZE // 4:
        print(f"  ⚠ 多数 triplet 已满足, 有效梯度有限")

    # ================================================================
    # 4. 梯度流动检查
    # ================================================================
    print("\n[4/6] 梯度流动检查...")
    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    with tf.GradientTape() as tape:
        e = model(imgs_batch, training=True)
        l = batch_hard_triplet_loss(e, lbl_tf, MARGIN)

    grads = tape.gradient(l, model.trainable_variables)

    # 详细打印每个变量的梯度
    print(f"  模型可训练变量总数: {len(model.trainable_variables)}")
    print(f"  全部变量名 (前10 + 后5):")
    all_names = [v.name for v in model.trainable_variables]
    for i, name in enumerate(all_names[:10]):
        print(f"    [{i}] {name}")
    if len(all_names) > 15:
        print(f"    ...")
    for i, name in enumerate(all_names[-5:]):
        print(f"    [{len(all_names)-5+i}] {name}")

    bb_grads, hd_grads = [], []
    zero_grad_vars = []
    for v, g in zip(model.trainable_variables, grads):
        gnorm = tf.linalg.global_norm([g]).numpy() if g is not None else -1
        name = v.name
        # 用更宽松的匹配: dense, embedding, kernel (最后一个), bias (最后一个)
        is_last_layer = (name == all_names[-1] or name == all_names[-2])
        if is_last_layer:
            hd_grads.append(g)
            print(f"  [可能是HEAD] {name}: grad_norm={gnorm:.6f}")
        else:
            bb_grads.append(g)
        if gnorm < 1e-8:
            zero_grad_vars.append(name)

    total_grad = tf.linalg.global_norm(grads).numpy()
    bb_norm = tf.linalg.global_norm(bb_grads).numpy() if bb_grads else 0
    hd_norm = tf.linalg.global_norm(hd_grads).numpy() if hd_grads else 0

    print(f"  总梯度范数: {total_grad:.4f}")
    print(f"  Backbone 梯度范数: {bb_norm:.4f} ({len(bb_grads)} vars)")
    print(f"  Head (最后2个变量) 梯度范数: {hd_norm:.4f} ({len(hd_grads)} vars)")
    if zero_grad_vars:
        print(f"  ⚠ 零梯度变量 ({len(zero_grad_vars)}):")
        for name in zero_grad_vars[:5]:
            print(f"      {name}")
        if len(zero_grad_vars) > 5:
            print(f"      ... 等 {len(zero_grad_vars)-5} 个")

    if total_grad < 1e-6:
        print(f"  ⚠ 严重: 梯度完全消失!")
    elif total_grad < 0.01:
        print(f"  ⚠ 梯度非常小, 学习会很慢")
    else:
        print(f"  ✓ 梯度正常流动")

    # ================================================================
    # 5. 快速训练测试 — 能否在小数据集上过拟合?
    # ================================================================
    print(f"\n[5/6] 快速训练测试 ({N_QUICK_STEPS} 步)...")
    print(f"  目标: 检查 loss 是否下降, embedding 是否学习")

    # 准备固定批次用于一致性监测
    fixed_imgs, fixed_lbls, _ = make_batch(paths, labels)
    fixed_lbls_tf = tf.constant(fixed_lbls)

    losses = []
    grad_norms_list = []
    separations = []
    t0 = time.time()

    for step in range(N_QUICK_STEPS):
        batch_imgs, batch_lbls, _ = make_batch(paths, labels)
        batch_lbls_tf = tf.constant(batch_lbls)

        with tf.GradientTape() as tape:
            e = model(batch_imgs, training=True)
            l = batch_hard_triplet_loss(e, batch_lbls_tf, MARGIN)

        grads = tape.gradient(l, model.trainable_variables)
        grads, gnorm = tf.clip_by_global_norm(grads, 5.0)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        losses.append(l.numpy())
        grad_norms_list.append(gnorm.numpy())

        if step % 10 == 0 or step == N_QUICK_STEPS - 1:
            # 在固定批次上评估分离度
            e_fixed = model(fixed_imgs, training=False).numpy()
            sd, dd = 0, 0
            n_s, n_d = 0, 0
            for i in range(BATCH_SIZE):
                for j in range(BATCH_SIZE):
                    if i == j:
                        continue
                    dist = euclidean_distance(e_fixed[i], e_fixed[j])
                    if fixed_lbls[i] == fixed_lbls[j]:
                        sd += dist; n_s += 1
                    else:
                        dd += dist; n_d += 1
            sep = dd/n_d - sd/n_s
            separations.append(sep)

            print(f"  Step {step:3d}: loss={l.numpy():.4f}, "
                  f"grad={gnorm.numpy():.4f}, separation={sep:.4f}")

    elapsed = time.time() - t0
    print(f"\n  耗时: {elapsed:.1f}s")
    print(f"  Loss 变化: {losses[0]:.4f} → {losses[-1]:.4f} "
          f"({'↓' if losses[-1] < losses[0] else '↑' if losses[-1] > losses[0] else '='})")
    print(f"  分离度变化: {separations[0]:.4f} → {separations[-1]:.4f}")

    loss_improved = losses[-1] < losses[0] - 0.01
    sep_improved = separations[-1] > separations[0] + 0.01

    if loss_improved and sep_improved:
        print(f"  ✓ 模型在少量步数内正在学习!")
    elif loss_improved:
        print(f"  ~ Loss 下降但分离度未改善, 继续观察")
    else:
        print(f"  ⚠ 模型未学习! Loss 和分离度均未改善")

    # ================================================================
    # 6. 最终诊断摘要
    # ================================================================
    print("\n" + "=" * 65)
    print("[6/6] 诊断摘要")
    print("=" * 65)

    issues = []

    if zero_dims > EMBEDDING_DIM // 2:
        issues.append("Embedding 坍塌: 超过半数维度无变化")
    if separation < 0.05:
        issues.append("初始分离度极低: 同人和异人距离无差异")
    if total_grad < 0.01:
        issues.append("梯度消失: 总梯度范数 < 0.01")
    if n_zero == BATCH_SIZE:
        issues.append("所有 triplet 已满足 (loss=0): 无有效学习信号")
    if losses[-1] >= losses[0] - 0.001:
        issues.append(f"{N_QUICK_STEPS} 步后 loss 未下降")

    if not issues:
        print("✓ 未发现明显问题。模型应该能正常训练。")
        print("  如果完整训练仍然失败, 可能是以下原因:")
        print("  - 数据集太大导致震荡 (尝试减小 MAX_TRAIN_PERSONS)")
        print("  - 需要更多 epoch (尝试 > 100)")
        print("  - 学习率需要调整 (尝试 0.0005 或余弦衰减)")
    else:
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")

    return issues


if __name__ == "__main__":
    diagnose()
