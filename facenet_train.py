"""
实验七 - FaceNet 算法训练脚本
==============================================
按文档要求实现：
  - MobileNet
  V1 轻量级主干网络（深度可分离卷积）
  - 128 维 Embedding 特征向量
  - L2 标准化
  - Triplet Loss（batch-hard mining）
  - 使用 CASIA-WebFace 训练，LFW 验证
==============================================
"""
import os
import time
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from utils import (
    CASIA_DATASET_PATH, LFW_DATASET_PATH, IMG_SIZE_FACENET,
    read_image_rgb, list_person_folders, euclidean_distance
)

# ============================================================
# 训练参数（按文档建议设置）
# ============================================================
BATCH_SIZE = 32
EMBEDDING_DIM = 128
MARGIN = 0.5
LEARNING_RATE = 0.0005
EPOCHS = 40
ALPHA = 0.5               # MobileNetV1 宽度乘子（轻量配置，平衡速度与精度）
PEOPLE_PER_BATCH = 8      # 每批次包含的人数
IMAGES_PER_PERSON = 4     # 每人的图片数 (P*K = 32 = batch_size)
MAX_TRAIN_PERSONS = 120   # 训练人数 (~47min, <1h)
CLASS_WEIGHT = 0.1        # 分类辅助loss权重，防止embedding坍塌

# 快速测试模式：设为 True 则只用 50 人在 10 分钟内验证训练是否正常
QUICK_TEST = False
QUICK_PERSONS = 50
QUICK_EPOCHS = 15

# 模型保存路径
MODEL_PATH = "facenet_model.keras"


# ============================================================
# 自定义层
# ============================================================

@keras.utils.register_keras_serializable(package="facenet")
class L2Normalize(layers.Layer):
    """L2 标准化层：将特征向量归一化到单位长度。"""
    def call(self, x):
        return tf.math.l2_normalize(x, axis=1)


# ============================================================
# FaceNet 主干网络 — MobileNetV1
# ============================================================

def build_facenet(input_shape=IMG_SIZE_FACENET + (3,), embedding_dim=EMBEDDING_DIM,
                  alpha=ALPHA, n_classes=None):
    """
    构建完整的 FaceNet 模型：
    MobileNetV1 Backbone → GlobalAvgPool → Dense(embedding_dim) → L2 Normalize
                                          → Dense(n_classes, softmax) [可选分类头]
    分类头通过交叉熵loss强制不同人产生不同embedding，防止坍塌。
    """
    backbone = keras.applications.MobileNet(
        input_shape=input_shape,
        alpha=alpha,
        include_top=False,
        weights='imagenet',
        pooling=None
    )

    inputs = backbone.input
    x = backbone.output
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = layers.Dense(embedding_dim, name='embedding')(x)

    embedding = L2Normalize(name='l2_normalize')(x)
    outputs = [embedding]

    if n_classes is not None:
        classifier = layers.Dense(n_classes, activation='softmax',
                                  name='classifier')(x)
        outputs.append(classifier)

    model = keras.Model(inputs, outputs, name='facenet')
    return model


# ============================================================
# Triplet Loss — batch-hard mining
# ============================================================

def batch_hard_triplet_loss(embeddings, labels, margin=MARGIN):
    """
    Batch-hard Triplet Loss。
    对批次中每个 anchor，选择 hardest positive 和 hardest negative。

    参数:
        embeddings: (batch_size, embedding_dim) L2 归一化后的特征向量
        labels: (batch_size,) 整数标签
        margin: 正负样本间隔常数
    返回: scalar loss
    """
    # 成对欧氏距离矩阵 (batch_size, batch_size)
    # ||a - b||^2 = 2 - 2*<a, b>   (因为 L2 归一化后 ||a|| = ||b|| = 1)
    pairwise_dist = 2.0 - 2.0 * tf.matmul(embeddings, embeddings, transpose_b=True)

    # 确保对角线距离为 0（避免浮点误差）
    batch_size = tf.shape(embeddings)[0]
    pairwise_dist = tf.linalg.set_diag(pairwise_dist, tf.zeros(batch_size))

    # 正样本掩码：相同标签且非自身
    labels_eq = tf.equal(tf.expand_dims(labels, 0), tf.expand_dims(labels, 1))
    mask_positive = tf.cast(labels_eq, tf.float32)
    mask_positive = tf.linalg.set_diag(mask_positive, tf.zeros(batch_size))

    # 负样本掩码
    mask_negative = tf.cast(tf.logical_not(labels_eq), tf.float32)

    # Hardest positive: 最大距离的正样本
    hardest_positive_dist = tf.reduce_max(
        pairwise_dist * mask_positive + (1.0 - mask_positive) * (-1e9),
        axis=1
    )

    # Hardest negative: 最小距离的负样本
    hardest_negative_dist = tf.reduce_min(
        pairwise_dist * mask_negative + (1.0 - mask_negative) * 1e9,
        axis=1
    )

    # Triplet loss: max(d(a,p) - d(a,n) + margin, 0)
    loss = tf.maximum(hardest_positive_dist - hardest_negative_dist + margin, 0.0)

    # 只对有效 triplet 求平均
    valid = tf.greater(loss, 1e-10)
    loss = tf.where(valid, loss, tf.zeros_like(loss))

    n_valid = tf.reduce_sum(tf.cast(valid, tf.float32))
    loss = tf.reduce_sum(loss) / tf.maximum(n_valid, 1.0)

    return loss


# ============================================================
# 数据生成器
# ============================================================

class TripletDataGenerator:
    """
    生成 P×K 结构的批次数据用于 Triplet Loss 训练。
    每批次包含 PEOPLE_PER_BATCH 个人，每人 IMAGES_PER_PERSON 张图片。
    labels 应为全局整数标签（同一个人共享同一整数），同时用于 triplet 和分类 loss。
    """

    def __init__(self, image_paths, labels, p=PEOPLE_PER_BATCH, k=IMAGES_PER_PERSON):
        self.image_paths = np.array(image_paths)
        self.labels = np.array(labels, dtype=np.int32)
        self.P = p
        self.K = k
        self.batch_size = p * k

        # 按标签分组
        self.label_to_indices = {}
        for i, label in enumerate(self.labels):
            self.label_to_indices.setdefault(int(label), []).append(i)

        # 只保留至少有 K 张图片的标签
        self.unique_labels = [
            lab for lab, idxs in self.label_to_indices.items()
            if len(idxs) >= k
        ]
        print(f"  可用于训练的类别数: {len(self.unique_labels)} "
              f"(每人 ≥{k} 张图片)")

    def __len__(self):
        total_images = sum(
            len(self.label_to_indices[lab]) for lab in self.unique_labels
        )
        return max(1, total_images // self.batch_size)

    def generate(self):
        """无限生成批次数据的生成器。标签直接使用全局整数ID。"""
        while True:
            selected_labels = np.random.choice(
                self.unique_labels, self.P, replace=False
            )

            batch_indices = []
            for label in selected_labels:
                indices = self.label_to_indices[label]
                chosen = np.random.choice(indices, self.K, replace=False)
                batch_indices.extend(chosen)

            batch_images = np.zeros(
                (self.batch_size,) + IMG_SIZE_FACENET + (3,), dtype=np.float32
            )
            for j, idx in enumerate(batch_indices):
                batch_images[j] = read_image_rgb(self.image_paths[idx])

            batch_labels = np.array(
                [self.labels[idx] for idx in batch_indices], dtype=np.int32
            )

            yield batch_images, batch_labels

    def to_dataset(self):
        """转换为 tf.data.Dataset。"""
        return tf.data.Dataset.from_generator(
            self.generate,
            output_signature=(
                tf.TensorSpec(shape=(self.batch_size,) + IMG_SIZE_FACENET + (3,),
                              dtype=tf.float32),
                tf.TensorSpec(shape=(self.batch_size,), dtype=tf.int32),
            )
        )


# ============================================================
# 验证工具
# ============================================================

def create_lfw_pairs(n_pairs=200, random_seed=42):
    """
    从 LFW 创建验证图片对（正样本对 + 负样本对）。
    返回: [(img1_path, img2_path, is_same), ...]
    """
    np.random.seed(random_seed)
    persons = list_person_folders(LFW_DATASET_PATH, min_images=2)

    pairs = []
    half = n_pairs // 2

    # 正样本对：同一人的两张不同图片
    for _ in range(half):
        name, images = persons[np.random.randint(len(persons))]
        if len(images) < 2:
            continue
        i, j = np.random.choice(len(images), 2, replace=False)
        pairs.append((images[i], images[j], True))

    # 负样本对：不同人的图片
    for _ in range(half):
        i, j = np.random.choice(len(persons), 2, replace=False)
        img1 = persons[i][1][np.random.randint(len(persons[i][1]))]
        img2 = persons[j][1][np.random.randint(len(persons[j][1]))]
        pairs.append((img1, img2, False))

    np.random.shuffle(pairs)
    return pairs


def validate_facenet(model, pairs):
    """
    在 LFW 图片对上验证 FaceNet 模型。
    返回: 不同阈值下的最佳准确率
    """
    embeddings = {}  # 缓存已计算的 embedding

    def get_embedding(path):
        if path not in embeddings:
            img = read_image_rgb(path)
            img_batch = np.expand_dims(img, axis=0)
            out = model(img_batch, training=False)
            # 模型输出 [embedding, classifier] 或单一的 embedding
            emb = out[0].numpy()[0] if isinstance(out, (list, tuple)) else out.numpy()[0]
            embeddings[path] = emb
        return embeddings[path]

    distances = []
    labels = []
    for img1, img2, is_same in pairs:
        emb1 = get_embedding(img1)
        emb2 = get_embedding(img2)
        dist = euclidean_distance(emb1, emb2)
        distances.append(dist)
        labels.append(1 if is_same else 0)

    distances = np.array(distances)
    labels = np.array(labels)

    # 搜索最佳阈值
    best_acc = 0.0
    best_thresh = 0.0
    for thresh in np.arange(0.2, 2.0, 0.05):
        preds = (distances < thresh).astype(np.int32)
        acc = np.mean(preds == labels)
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh

    return best_acc, best_thresh, len(pairs)


# ============================================================
# 训练主程序
# ============================================================

def main():
    global MAX_TRAIN_PERSONS, EPOCHS

    print("=" * 60)
    print("实验七 - FaceNet 算法训练")
    print("=" * 60)

    # 快速测试模式：覆盖参数以在 10 分钟内完成验证
    if QUICK_TEST:
        MAX_TRAIN_PERSONS = min(MAX_TRAIN_PERSONS, QUICK_PERSONS)
        EPOCHS = QUICK_EPOCHS
        print(f"\n  *** 快速测试模式: {MAX_TRAIN_PERSONS}人, {EPOCHS}轮 ***\n")

    # ---------- 1. 加载 CASIA-WebFace 训练数据 ----------
    print("\n[1/5] 加载 CASIA-WebFace 数据集...")
    persons = list_person_folders(CASIA_DATASET_PATH, min_images=IMAGES_PER_PERSON)

    if MAX_TRAIN_PERSONS and len(persons) > MAX_TRAIN_PERSONS:
        np.random.seed(42)
        indices = np.random.choice(len(persons), MAX_TRAIN_PERSONS, replace=False)
        persons = [persons[i] for i in indices]

    train_paths, train_labels_str = [], []
    for name, images in persons:
        for img_path in images:
            if os.path.basename(img_path) == "010.jpg":
                continue
            train_paths.append(img_path)
            train_labels_str.append(name)

    # 转换为全局整数标签（分类头需要）
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    train_labels_int = le.fit_transform(train_labels_str)
    n_classes = len(le.classes_)

    print(f"  训练人数: {len(persons)}")
    print(f"  训练图片总数: {len(train_paths)}")
    print(f"  分类头类别数: {n_classes}")

    # ---------- 2. 准备验证数据 ----------
    print("\n[2/5] 准备 LFW 验证数据...")
    val_pairs = create_lfw_pairs(n_pairs=200, random_seed=42)
    print(f"  验证图片对: {len(val_pairs)}")

    # ---------- 3. 构建模型 ----------
    print("\n[3/5] 构建 FaceNet 模型 (MobileNetV1 + 分类头)...")
    input_shape = IMG_SIZE_FACENET + (3,)
    model = build_facenet(input_shape=input_shape, alpha=ALPHA, n_classes=n_classes)

    # 打印模型结构
    model.summary()
    total_params = model.count_params()
    trainable_params = sum(w.numpy().size for w in model.trainable_weights)
    print(f"  总参数量: {total_params:,}, 可训练参数量: {trainable_params:,}")

    # 训练前验证：模型输出是 [embedding, classifier_probs]，取 embedding
    print("  训练前 Embedding 验证...")
    lfw_check = list_person_folders(LFW_DATASET_PATH, min_images=1)
    test_imgs = []
    for _, imgs in lfw_check[:4]:
        test_imgs.append(read_image_rgb(imgs[0]))
    test_batch = np.stack(test_imgs, axis=0)
    test_out = model(test_batch, training=False)
    test_embs = test_out[0].numpy()  # 取 embedding 输出
    d01 = euclidean_distance(test_embs[0], test_embs[1])
    d02 = euclidean_distance(test_embs[0], test_embs[2])
    print(f"  不同人距离: {d01:.3f}, {d02:.3f} (应 > 0.3)")
    if d01 < 0.1 or d02 < 0.1:
        print("  ⚠ 警告: Embedding 距离过小，模型可能未正确初始化!")

    # ---------- 4. 创建数据生成器 ----------
    print("\n[4/5] 创建数据生成器...")
    generator = TripletDataGenerator(train_paths, train_labels_int)
    dataset = generator.to_dataset()
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    steps_per_epoch = min(len(generator), 300)  # 限制每 epoch 的步数
    print(f"  每 epoch 步数: {steps_per_epoch}")

    # ---------- 5. 训练 ----------
    print("\n[5/5] 开始训练...")
    print(f"  批次大小: {BATCH_SIZE}")
    print(f"  Embedding 维度: {EMBEDDING_DIM}")
    print(f"  Margin: {MARGIN}")
    print(f"  初始学习率: {LEARNING_RATE}")
    print(f"  训练轮数: {EPOCHS}")
    print(f"  训练人数: {MAX_TRAIN_PERSONS}")
    print(f"  MobileNetV1 alpha: {ALPHA}")

    # 余弦学习率衰减
    total_steps = EPOCHS * steps_per_epoch
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE,
        decay_steps=total_steps,
        alpha=0.01  # 最终 lr = 0.01 * 0.001 = 1e-5
    )
    optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)

    # 损失/准确率记录
    history = {'loss': [], 'trip_loss': [], 'cls_loss': [],
               'val_acc': [], 'val_thresh': [],
               'd_pos': [], 'd_neg': [], 'lr': []}

    best_val_acc = 0.0
    global_step = 0

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        epoch_losses = []
        epoch_trip_losses = []
        epoch_cls_losses = []
        grad_norms = []
        epoch_d_pos, epoch_d_neg = [], []

        for step, (batch_imgs, batch_labels) in enumerate(dataset.take(steps_per_epoch)):
            with tf.GradientTape() as tape:
                out = model(batch_imgs, training=True)
                embeddings, class_probs = out[0], out[1]

                # Triplet loss (batch-hard)
                trip_loss = batch_hard_triplet_loss(embeddings, batch_labels, MARGIN)

                # 分类辅助 loss (防止 embedding 坍塌)
                cls_loss = tf.reduce_mean(
                    tf.keras.losses.sparse_categorical_crossentropy(
                        batch_labels, class_probs))

                total_loss = trip_loss + CLASS_WEIGHT * cls_loss

                # 监控 d_pos, d_neg
                pairwise = 2.0 - 2.0 * tf.matmul(embeddings, embeddings, transpose_b=True)
                bs = tf.shape(embeddings)[0]
                pairwise = tf.linalg.set_diag(pairwise, tf.zeros(bs))
                labels_eq = tf.equal(tf.expand_dims(batch_labels, 0),
                                     tf.expand_dims(batch_labels, 1))
                mask_pos = tf.cast(labels_eq, tf.float32)
                mask_pos = tf.linalg.set_diag(mask_pos, tf.zeros(bs))
                mask_neg = tf.cast(tf.logical_not(labels_eq), tf.float32)
                d_pos = tf.reduce_max(
                    pairwise * mask_pos + (1.0 - mask_pos) * (-1e9), axis=1)
                d_neg = tf.reduce_min(
                    pairwise * mask_neg + (1.0 - mask_neg) * 1e9, axis=1)

            grads = tape.gradient(total_loss, model.trainable_variables)
            grads, gnorm = tf.clip_by_global_norm(grads, 5.0)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

            epoch_losses.append(total_loss.numpy())
            epoch_trip_losses.append(trip_loss.numpy())
            epoch_cls_losses.append(cls_loss.numpy())
            epoch_d_pos.append(tf.reduce_mean(d_pos).numpy())
            epoch_d_neg.append(tf.reduce_mean(d_neg).numpy())
            grad_norms.append(gnorm.numpy())
            global_step += 1

        avg_loss = np.mean(epoch_losses)
        avg_trip = np.mean(epoch_trip_losses)
        avg_cls = np.mean(epoch_cls_losses)
        avg_grad = np.mean(grad_norms) if grad_norms else 0
        avg_d_pos = np.mean(epoch_d_pos) if epoch_d_pos else 0
        avg_d_neg = np.mean(epoch_d_neg) if epoch_d_neg else 0
        current_lr = lr_schedule(global_step).numpy()

        # 验证
        val_acc, val_thresh, n_val = validate_facenet(model, val_pairs)

        history['loss'].append(avg_loss)
        history['trip_loss'].append(avg_trip)
        history['cls_loss'].append(avg_cls)
        history['val_acc'].append(val_acc)
        history['val_thresh'].append(val_thresh)
        history['d_pos'].append(avg_d_pos)
        history['d_neg'].append(avg_d_neg)
        history['lr'].append(current_lr)

        epoch_time = time.time() - epoch_start

        grad_status = "OK" if avg_grad > 1e-6 else "DEAD"
        sep_sq = avg_d_neg - avg_d_pos
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Loss: {avg_loss:.4f} (T:{avg_trip:.3f} C:{avg_cls:.3f}) | "
              f"d_pos²: {avg_d_pos:.3f} d_neg²: {avg_d_neg:.3f} Δ²: {sep_sq:+.3f} | "
              f"Grad: {avg_grad:.4f}({grad_status}) | "
              f"Val: {val_acc:.2%} thr={val_thresh:.2f} | "
              f"lr: {current_lr:.6f} | "
              f"{epoch_time:.0f}s")

        if avg_d_pos > avg_d_neg + 0.1:
            print(f"  ⚠ d_pos² > d_neg²: 同人距离比异人还大!")
        if avg_grad < 0.01:
            print(f"  ⚠ 梯度接近消失")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save(MODEL_PATH)
            print(f"  >>> 最佳模型已保存 (val_acc={best_val_acc:.2%})")

    print(f"\n训练完成。最佳验证准确率: {best_val_acc:.2%}")
    print(f"模型已保存至: {MODEL_PATH}")

    # 保存训练历史
    np.savez("training_history.npz",
             loss=np.array(history['loss']),
             trip_loss=np.array(history['trip_loss']),
             cls_loss=np.array(history['cls_loss']),
             val_acc=np.array(history['val_acc']),
             val_thresh=np.array(history['val_thresh']),
             d_pos=np.array(history['d_pos']),
             d_neg=np.array(history['d_neg']),
             lr=np.array(history['lr']))
    print("训练历史已保存至: training_history.npz")


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    main()
