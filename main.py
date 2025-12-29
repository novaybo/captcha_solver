"""
CAPTCHA Solver AI - Eğitim Amaçlı
Kullanılan Dataset: https://www.kaggle.com/fournierp/captcha-version-2-images
"""

import os
import numpy as np
import cv2
import string
import random
from pathlib import Path
from collections import Counter

# Ensure TensorFlow XLA can find libdevice (fixes: libdevice not found at ./libdevice.10.bc)
libdevice_candidates = [
    "/usr/lib/nvidia-cuda-toolkit/libdevice",
    "/usr/local/cuda/nvvm/libdevice",
    "/usr/local/cuda/lib/nvvm/libdevice",
]
for p in libdevice_candidates:
    if os.path.exists(os.path.join(p, "libdevice.10.bc")):
        os.environ.setdefault("XLA_FLAGS", f"--xla_gpu_cuda_data_dir={p}")
        print(f"XLA_FLAGS set to {os.environ['XLA_FLAGS']}")
        break

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras import callbacks as tf_callbacks

from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("TensorFlow Version:", tf.__version__)

# ==================== 1. DATASET İNDİRME VE HAZIRLAMA ====================

class CaptchaDataset:
    """CAPTCHA Dataset yükleyici ve işleyici"""
    
    def __init__(self, dataset_path="samples", img_height=50, img_width=200):
        self.dataset_path = dataset_path
        self.img_height = img_height
        self.img_width = img_width
        
        # Kullanılacak karakterler (sayılar + harfler)
        self.characters = string.digits + string.ascii_lowercase
        print(f"Toplam karakter sayısı: {len(self.characters)}")
        print(f"Karakterler: {self.characters}")
        
        # Karakter mapping (integers for indexing)
        self.char_to_num = {char: idx for idx, char in enumerate(self.characters)}
        self.num_to_char = {idx: char for idx, char in enumerate(self.characters)}
        
    def load_dataset(self):
        """Dataset'i yükle ve hazırla"""
        print(f"Dataset yükleniyor: {self.dataset_path}")
        
        image_paths = []
        labels = []
        
        # Tüm resim dosyalarını bul
        for img_file in Path(self.dataset_path).glob("*.png"):
            image_paths.append(str(img_file))
            
            # Dosya adından label'ı al (örn: 2b3c4.png -> 2b3c4)
            label = img_file.stem
            labels.append(label)
        
        print(f"Toplam {len(image_paths)} görsel yüklendi")
        
        # Dataset istatistikleri
        label_lengths = [len(label) for label in labels]
        print(f"Label uzunlukları: {Counter(label_lengths)}")
        print(f"Örnek labels: {labels[:5]}")
        
        return image_paths, labels
    
    def preprocess_image(self, img_path):
        """Görseli ön işle"""
        # Görseli yükle
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Yeniden boyutlandır
        img = cv2.resize(img, (self.img_width, self.img_height))
        
        # Normalize et (0-1 arası)
        img = img.astype(np.float32) / 255.0
        
        # Transpose ve expand dimensions
        img = np.expand_dims(img, axis=-1)  # (height, width, 1)
        
        return img
    
    def encode_label(self, label):
        """Label'ı sayısal forma çevir"""
        # Her karakter için one-hot encoding
        encoded = []
        for char in label:
            # Karakteri sayıya çevir
            num = self.char_to_num[char]
            encoded.append(num)
        
        return np.array(encoded)
    
    def decode_label(self, encoded):
        """Sayısal label'ı metne çevir"""
        label = ""
        for num in encoded:
            if num != -1:  # -1 padding için
                label += self.num_to_char[num]
        return label
    
    def create_data_generator(self, image_paths, labels, batch_size=32, augment=False):
        """Data generator oluştur"""
        
        def data_generator():
            while True:
                indices = np.arange(len(image_paths))
                np.random.shuffle(indices)
                
                for start in range(0, len(indices), batch_size):
                    batch_idx = indices[start:start + batch_size]
                    
                    batch_images = []
                    batch_labels = [[] for _ in range(5)]  # 5 output için 5 label listesi
                    
                    for idx in batch_idx:
                        img = self.preprocess_image(image_paths[idx])
                        batch_images.append(img)

                        label = labels[idx]
                        # Her karakter için ayrı label
                        for i in range(5):
                            if i < len(label):
                                char_idx = self.char_to_num[label[i]]
                            else:
                                char_idx = 0
                            one_hot = np.zeros(36)
                            one_hot[char_idx] = 1
                            batch_labels[i].append(one_hot)
                    
                    batch_images = np.array(batch_images)
                    batch_labels = [np.array(labels) for labels in batch_labels]
                    
                    yield batch_images, batch_labels  # 5 output
        
        return data_generator
    
    def augment_batch(self, batch_images):
        """Apply stronger data augmentation per image: rotate, translate, noise, brightness/contrast, blur, random erase"""
        augmented = []
        for img in batch_images:
            img0 = img.squeeze()
            rows, cols = img0.shape[:2]

            # Random rotation
            angle = random.uniform(-8, 8)
            M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
            img_aug = cv2.warpAffine(img0, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)

            # Random translation
            tx = int(random.uniform(-0.05, 0.05) * cols)
            ty = int(random.uniform(-0.05, 0.05) * rows)
            T = np.float32([[1, 0, tx], [0, 1, ty]])
            img_aug = cv2.warpAffine(img_aug, T, (cols, rows), borderMode=cv2.BORDER_REFLECT)

            # Random contrast & brightness
            alpha = random.uniform(0.9, 1.1)  # contrast
            beta = random.uniform(-0.05, 0.05)  # brightness (as fraction)
            img_aug = np.clip(img_aug * alpha + beta, 0, 1)

            # Random gaussian blur (occasionally)
            if random.random() < 0.3:
                k = random.choice([1, 3, 5])
                if k > 1:
                    img_aug = cv2.GaussianBlur(img_aug, (k, k), 0)

            # Random shear (affine)
            if random.random() < 0.2:
                shear = random.uniform(-0.12, 0.12)
                M_shear = np.array([[1, shear, 0], [0, 1, 0]], dtype=np.float32)
                img_aug = cv2.warpAffine(img_aug, M_shear, (cols, rows), borderMode=cv2.BORDER_REFLECT)

            # Random noise
            noise = np.random.normal(0, 0.03, img_aug.shape)
            img_aug = img_aug + noise
            img_aug = np.clip(img_aug, 0, 1)

            # Random erase (cutout) - more aggressive
            if random.random() < 0.35:
                h = int(rows * random.uniform(0.05, 0.35))
                w = int(cols * random.uniform(0.05, 0.35))
                y0 = random.randint(0, rows - h)
                x0 = random.randint(0, cols - w)
                img_aug[y0:y0+h, x0:x0+w] = np.random.rand()

            # Small chance to apply a dark occlusion (simulate ink blot)
            if random.random() < 0.12:
                h = int(rows * random.uniform(0.02, 0.12))
                w = int(cols * random.uniform(0.02, 0.12))
                y0 = random.randint(0, rows - h)
                x0 = random.randint(0, cols - w)
                img_aug[y0:y0+h, x0:x0+w] = np.random.uniform(0, 0.3)

            img_aug = np.expand_dims(img_aug, axis=-1)
            augmented.append(img_aug)

        return np.array(augmented)

# ==================== 2. MODEL OLUŞTURMA ====================

class CaptchaSolverModel:
    #"""CAPTCHA çözücü CNN + RNN modeli"""
    
    def __init__(self, num_chars, max_length=5, img_height=50, img_width=200):
        self.num_chars = num_chars
        self.max_length = max_length
        self.img_height = img_height
        self.img_width = img_width
        
    def build_model(self, use_sequence=False):
        input_img = layers.Input(shape=(50, 200, 1))

        # Block 1
        x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(input_img)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2,2))(x)

        # Block 2
        x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2,2))(x)

        # Block 3
        x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2,2))(x)

        # Shared embedding
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.4)(x)

        if use_sequence:
            # Convert embedding into a sequence using a small recurrent + attention head
            seq = layers.RepeatVector(self.max_length)(x)  # (batch, seq_len, features)
            # Project into a higher dimensional space for attention
            seq = layers.Dense(256, activation='relu')(seq)
            # Self-attention to allow positions to communicate
            attn = layers.MultiHeadAttention(num_heads=4, key_dim=64)(seq, seq)
            seq = layers.Add()([seq, attn])
            seq = layers.LayerNormalization()(seq)
            # Follow with a recurrent encoder to model positional dependencies
            seq = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(seq)
            outputs = layers.TimeDistributed(layers.Dense(self.num_chars, activation='softmax'), name='sequence_output')(seq)
            model = models.Model(inputs=input_img, outputs=outputs)
            return model

        # Default: independent outputs per character (previous behavior)
        outputs = [layers.Dense(self.num_chars, activation='softmax', name=f'output_{i}')(x) for i in range(self.max_length)]
        model = models.Model(inputs=input_img, outputs=outputs)
        return model
    
    def compile_model(self, model):
        """Modeli compile et; supports both multi-output and sequence models."""
        optimizer = keras.optimizers.Adam(learning_rate=0.001)

        # Detect if this is a sequence model: check named output 'sequence_output' or single 3D output
        is_sequence = 'sequence_output' in model.output_names or (len(model.outputs) == 1 and getattr(model.outputs[0].shape, 'rank', None) == 3)

        if is_sequence:
            model.compile(
                optimizer=optimizer,
                loss='sparse_categorical_crossentropy',
                metrics=[keras.metrics.SparseCategoricalAccuracy(name='sparse_acc')]
            )
            return model

        # Default: multi-output per position
        model.compile(
            optimizer=optimizer,
            loss=['categorical_crossentropy' for _ in range(self.max_length)],
            metrics=[keras.metrics.CategoricalAccuracy(name=f'acc_{i}') for i in range(self.max_length)]
        )

        return model

# ==================== 3. EĞİTİM ====================

class CaptchaTrainer:
    """Model eğitici sınıfı"""
    
    def __init__(self, dataset, model):
        self.dataset = dataset
        self.model = model

    def prepare_multi_output_labels(self, labels, char_dict):
        y_dict = {}

        for i in range(5):
            y_output = []
            for label in labels:
                # DEBUG: Print what label is
                print(f"DEBUG: label={label}, type={type(label)}")

                one_hot = np.zeros(36, dtype=np.float32)  # ← EXPLICIT float32

                if i < len(label):
                    # Make sure char_dict returns int, not string
                    char_idx = int(char_dict[label[i]])  # ← Convert to int
                    one_hot[char_idx] = 1.0  # ← 1.0 not 1
                y_output.append(one_hot)

            y_array = np.array(y_output, dtype=np.float32)
            print(f"output_{i} shape: {y_array.shape}, dtype: {y_array.dtype}")
            y_dict[f'output_{i}'] = y_array

        return y_dict
        
    def train(self, train_paths, train_labels, batch_size=32, epochs=10, augment=False):
        # Optional small held-out eval set for quick per-epoch evaluation
        eval_samples = int(os.environ.get('EVAL_SAMPLES', '50'))
        eval_paths = []
        eval_labels = []
        if eval_samples and eval_samples < len(train_paths):
            eval_indices = set(np.random.choice(len(train_paths), eval_samples, replace=False))
            eval_paths = [p for i, p in enumerate(train_paths) if i in eval_indices]
            eval_labels = [l for i, l in enumerate(train_labels) if i in eval_indices]
            # Filter out eval items from training
            train_paths = [p for i, p in enumerate(train_paths) if i not in eval_indices]
            train_labels = [l for i, l in enumerate(train_labels) if i not in eval_indices]

        # 1. Load images
        X_train = []
        for path in train_paths:
            img = self.dataset.preprocess_image(path)
            X_train.append(img)
        X_train = np.array(X_train)

        # 2. DEBUG: Check labels
        print("DEBUG - First 3 labels:", train_labels[:3])
        print("DEBUG - Type:", type(train_labels[0]))

        # Determine if we'll train a sequence head (shared recurrent) or the default multi-output
        use_sequence = os.environ.get('USE_SEQUENCE', '0').lower() in ('1', 'true', 'yes')

        if use_sequence:
            # Prepare sequence labels as integer arrays
            seq_len = int(self.model.output_shape[1])
            y_seq = []
            for label in train_labels:
                arr = [self.dataset.char_to_num[ch] for ch in label]
                if len(arr) < seq_len:
                    arr = arr + [0] * (seq_len - len(arr))
                y_seq.append(arr[:seq_len])
            y_seq = np.array(y_seq, dtype=np.int32)

            # Apply augmentation duplication
            if augment:
                print("Applying data augmentation to training set (sequence labels)...")
                aug_images = self.dataset.augment_batch(X_train)
                X_train = np.concatenate([X_train, aug_images], axis=0)
                y_seq = np.concatenate([y_seq, y_seq], axis=0)

            # Shuffle
            idxs = np.arange(len(X_train))
            np.random.shuffle(idxs)
            X_train = X_train[idxs]
            y_seq = y_seq[idxs]

            # Debug
            print(f"DEBUG - sequence labels shape: {y_seq.shape}, dtype: {y_seq.dtype}")
            y_dict = None
        else:
            # 3. Prepare labels PROPERLY (multi-output)
            y_dict = {}
            for i in range(5):
                y_output = []
                for label_str in train_labels:  # label_str is string like "2b3c4"
                    one_hot = np.zeros(36, dtype=np.float32)
                    if i < len(label_str):
                        # Normalize and validate character
                        char = label_str[i].lower()
                        if char not in self.dataset.char_to_num:
                            raise ValueError(f"Unknown character '{char}' in label '{label_str}'")
                        char_idx = self.dataset.char_to_num[char]
                        one_hot[char_idx] = 1.0
                    y_output.append(one_hot)

                y_dict[f'output_{i}'] = np.array(y_output, dtype=np.float32)

            # Apply data augmentation (duplicate dataset with augmented images)
            if augment:
                print("Applying data augmentation to training set...")
                aug_images = self.dataset.augment_batch(X_train)
                X_train = np.concatenate([X_train, aug_images], axis=0)
                for i in range(5):
                    y = y_dict[f'output_{i}']
                    y_dict[f'output_{i}'] = np.concatenate([y, y], axis=0)

            # Shuffle training data
            idxs = np.arange(len(X_train))
            np.random.shuffle(idxs)
            X_train = X_train[idxs]
            for i in range(5):
                y_dict[f'output_{i}'] = y_dict[f'output_{i}'][idxs]

            # 4. Train
            # Debug: verify outputs are numeric float32 arrays and shapes align with model
            for k, v in y_dict.items():
                print(f"DEBUG - {k}: dtype={v.dtype}, shape={v.shape}")

        # Build validation split EXPLICITLY so we can compute exact-match on val set
        if use_sequence:
            # Prepare sequence labels as integer arrays
            seq_len = int(self.model.output_shape[1])
            y_seq = []
            for label in train_labels:
                arr = [self.dataset.char_to_num[ch] for ch in label]
                # ensure length
                if len(arr) < seq_len:
                    arr = arr + [0] * (seq_len - len(arr))
                y_seq.append(arr[:seq_len])
            y_seq = np.array(y_seq, dtype=np.int32)

            if augment:
                y_seq = np.concatenate([y_seq, y_seq], axis=0)

            # Train/val split
            X_train_final, X_val, y_train_final, y_val = train_test_split(
                X_train, y_seq, test_size=0.2, random_state=42
            )

        else:
            # Multi-output: split X and each y array together
            y_arrays = [y_dict[f'output_{i}'] for i in range(len(self.model.outputs))]
            arrays = [X_train] + y_arrays
            splits = train_test_split(*arrays, test_size=0.2, random_state=42)

            X_train_final = splits[0]
            X_val = splits[1]
            y_train_parts = splits[2::2]
            y_val_parts = splits[3::2]
            y_train_final = {f'output_{i}': y_train_parts[i] for i in range(len(y_train_parts))}
            y_val = {f'output_{i}': y_val_parts[i] for i in range(len(y_val_parts))}

        # Custom callback: compute exact-match accuracy on the validation set and log confusion
        class ExactMatchCallback(tf_callbacks.Callback):
            def __init__(self, model_ref, dataset, X_val, y_val, use_sequence=False, eval_log='eval_log.csv', conf_log='confusion_log.csv'):
                super().__init__()
                self.model_ref = model_ref
                self.dataset = dataset
                self.X_val = X_val
                self.y_val = y_val
                self.use_sequence = use_sequence
                self.eval_log = eval_log
                self.conf_log = conf_log

            def on_epoch_end(self, epoch, logs=None):
                try:
                    tta = int(os.environ.get('TTA', '0'))
                    pred_texts = predict_with_tta(self.model_ref, self.dataset, self.X_val, tta=tta)
                    true_texts = []
                    if self.use_sequence:
                        true_texts = [''.join(self.dataset.num_to_char[int(x)] for x in row) for row in self.y_val]
                    else:
                        # reconstruct true_texts from dict y_val
                        n = self.X_val.shape[0]
                        for i in range(n):
                            t = ''
                            for k in range(len(self.y_val)):
                                onehot = self.y_val[f'output_{k}'][i]
                                idx = int(np.argmax(onehot))
                                t += self.dataset.characters[idx]
                            true_texts.append(t)

                    # exact match
                    correct = sum(1 for p, t in zip(pred_texts, true_texts) if p == t)
                    exact_acc = correct / len(true_texts) * 100

                    # per-position counters
                    max_len = max(len(t) for t in true_texts)
                    pos_counters = [Counter() for _ in range(max_len)]
                    pos_total = [0] * max_len
                    pos_correct = [0] * max_len

                    for p, t in zip(pred_texts, true_texts):
                        for i in range(max_len):
                            pos_total[i] += 1
                            pred_char = p[i] if i < len(p) else None
                            true_char = t[i] if i < len(t) else None
                            if pred_char is not None:
                                pos_counters[i][pred_char] += 1
                            if pred_char == true_char and true_char is not None:
                                pos_correct[i] += 1

                    pos_accs = [pos_correct[i] / pos_total[i] * 100 for i in range(max_len)]

                    # Append to eval_log.csv
                    header = ['epoch', 'samples', 'exact_acc'] + [f'pos_{i}' for i in range(max_len)] + [f'most_pred_{i}' for i in range(max_len)]
                    exists = os.path.exists(self.eval_log)
                    with open(self.eval_log, 'a', encoding='utf-8') as fh:
                        if not exists:
                            fh.write(','.join(header) + '\n')
                        row = [str(epoch+1), str(len(true_texts)), f"{exact_acc:.4f}"]
                        for a in pos_accs:
                            row.append(f"{a:.4f}")
                        for c in pos_counters:
                            row.append(c.most_common(1)[0][0] if c else '')
                        fh.write(','.join(row) + '\n')

                    # Append confusion details (epoch,pos,true,pred,count)
                    pos_confusions = [Counter() for _ in range(max_len)]
                    for p, t in zip(pred_texts, true_texts):
                        for i in range(max_len):
                            pred_char = p[i] if i < len(p) else None
                            true_char = t[i] if i < len(t) else None
                            pos_confusions[i][(true_char, pred_char)] += 1

                    with open('confusion_log.csv', 'a', encoding='utf-8') as fhc:
                        if fhc.tell() == 0:
                            fhc.write('epoch,pos,true,pred,count\n')
                        for pos in range(max_len):
                            for ((true_char, pred_char), cnt) in pos_confusions[pos].items():
                                fhc.write(f"{epoch+1},{pos},{true_char if true_char is not None else ''},{pred_char if pred_char is not None else ''},{cnt}\n")

                    # expose to logs so ModelCheckpoint can monitor
                    if logs is not None:
                        logs['val_exact_match'] = exact_acc

                    print(f"[Epoch {epoch+1}] val_exact_match: {exact_acc:.2f}% | pos_accs: {[f'{a:.2f}' for a in pos_accs]}")
                except Exception as e:
                    print(f"ExactMatchCallback failed: {e}")

        # Add callbacks: CSV logger, LR scheduler, early stop, and our exact-match monitor
        cb_list = []
        cb_list.append(tf_callbacks.CSVLogger('training_log.csv', append=True))
        cb_list.append(tf_callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1))
        cb_list.append(tf_callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1))
        # Save best model by exact-match
        cb_list.append(tf_callbacks.ModelCheckpoint('best_captcha_model.keras', monitor='val_exact_match', mode='max', save_best_only=True))

        # Optional Exponential Moving Average (EMA) callback to maintain smoothed weights for evaluation
        class ExponentialMovingAverageCallback(tf_callbacks.Callback):
            def __init__(self, dataset, X_val, y_val, decay=None, save_path='best_ema_model.keras'):
                super().__init__()
                self.dataset = dataset
                self.X_val = X_val
                self.y_val = y_val
                self.decay = float(decay) if decay is not None else float(os.environ.get('EMA_DECAY', '0.999'))
                self.save_path = save_path
                self.shadow = None
                self.best = -1.0

            def on_train_begin(self, logs=None):
                try:
                    self.shadow = [w.copy() for w in self.model.get_weights()]
                except Exception:
                    self.shadow = None

            def on_epoch_end(self, epoch, logs=None):
                try:
                    if self.shadow is None:
                        self.shadow = [w.copy() for w in self.model.get_weights()]
                        return
                    # update moving average
                    current = self.model.get_weights()
                    for i in range(len(current)):
                        self.shadow[i] = self.decay * self.shadow[i] + (1.0 - self.decay) * current[i]

                    # Evaluate using EMA weights by temporarily swapping
                    orig = self.model.get_weights()
                    self.model.set_weights(self.shadow)
                    # Compute exact match on validation set
                    preds = self.model.predict(self.X_val, verbose=0)
                    pred_texts = []
                    true_texts = []
                    if isinstance(preds, list):
                        for b in range(self.X_val.shape[0]):
                            s = ''.join(self.dataset.characters[int(np.argmax(out[b]))] for out in preds)
                            pred_texts.append(s)
                        # reconstruct true_texts
                        for i in range(self.X_val.shape[0]):
                            t = ''
                            for k in range(len(self.y_val)):
                                onehot = self.y_val[f'output_{k}'][i]
                                idx = int(np.argmax(onehot))
                                t += self.dataset.characters[idx]
                            true_texts.append(t)
                    else:
                        pred_idxs = np.argmax(preds, axis=-1)
                        for i in range(pred_idxs.shape[0]):
                            s = ''.join(self.dataset.num_to_char[int(ch)] for ch in pred_idxs[i])
                            pred_texts.append(s)
                        true_texts = [''.join(self.dataset.num_to_char[int(x)] for x in row) for row in self.y_val]

                    correct = sum(1 for p, t in zip(pred_texts, true_texts) if p == t)
                    exact_acc = correct / len(true_texts) * 100
                    print(f"[EMA Epoch {epoch+1}] EMA val_exact_match: {exact_acc:.2f}%")

                    # save EMA weights if improved
                    if exact_acc > self.best:
                        self.best = exact_acc
                        try:
                            self.model.save(self.save_path)
                            print(f"Saved improved EMA model to {self.save_path} (exact={exact_acc:.4f})")
                        except Exception as e:
                            print(f"Could not save EMA model: {e}")

                    # restore original weights
                    self.model.set_weights(orig)
                except Exception as e:
                    print(f"EMA callback failed: {e}")

        # Optionally enable EMA if environment requests it
        if os.environ.get('USE_EMA', '0').lower() in ('1', 'true', 'yes'):
            print("Using ExponentialMovingAverageCallback with decay=", os.environ.get('EMA_DECAY', '0.999'))
            cb_list.append(ExponentialMovingAverageCallback(self.dataset, X_val, y_val))

        # Optionally enable class-weighted focal loss or targeted augmentation from environment vars
        use_class_weights = os.environ.get('USE_CLASS_WEIGHTS', '0').lower() in ('1', 'true', 'yes')
        use_focal = os.environ.get('USE_FOCAL', '0').lower() in ('1', 'true', 'yes')
        targeted_aug = os.environ.get('TARGETED_AUGMENT', '0').lower() in ('1', 'true', 'yes')

        # Add held-out quick evaluation if provided
        if eval_paths:
            def _on_epoch_end_quick(epoch, logs):
                try:
                    print(f"\n[Epoch {epoch+1}] Quick eval on held-out set:")
                    quick_evaluate(self.model, self.dataset, eval_paths, eval_labels, num_samples=min(50, len(eval_paths)), epoch=epoch+1)
                except Exception as e:
                    print(f"Quick eval failed: {e}")

            cb_list.append(tf_callbacks.LambdaCallback(on_epoch_end=_on_epoch_end_quick))

        # Attach exact match callback with validation data
        # Optionally compute class weights and recompile with focal/weighted loss (sequence-mode)
        if use_sequence and (use_class_weights or use_focal or targeted_aug):
            print("Applying advanced training strategies: ", { 'class_weights': use_class_weights, 'focal': use_focal, 'targeted_aug': targeted_aug })
            # compute class weights from training labels (before augmentation)
            all_labels = train_labels
            class_weights = compute_class_weights_from_labels(all_labels, self.dataset)

            # targeted augmentation based on past confusions
            if targeted_aug and os.path.exists('confusion_log.csv'):
                conf = analyze_confusions(conf_log='confusion_log.csv', top_n=10)
                conf_pairs = conf.get('top_pairs', [])
                times = int(os.environ.get('TARGETED_AUG_TIMES', '10'))
                add_imgs, add_labs = targeted_augment_samples(train_paths, train_labels, self.dataset, conf_pairs, times=times)
                if add_imgs:
                    print(f"Adding {len(add_imgs)} targeted augmented samples to training set (times={times})")
                    X_train_final = np.concatenate([X_train_final, np.array(add_imgs)], axis=0)
                    # expand y_train_final (sequence)
                    if isinstance(y_train_final, np.ndarray):
                        y_train_final = np.concatenate([y_train_final, np.array([[self.dataset.char_to_num[c] for c in lab] for lab in add_labs])], axis=0)

            # choose loss
            if use_focal:
                loss_fn = weighted_sparse_categorical_focal_loss(class_weights=class_weights, gamma=float(os.environ.get('FOCAL_GAMMA', '2.0')))
            elif use_class_weights:
                # wrap class weights into focal loss with gamma 0
                loss_fn = weighted_sparse_categorical_focal_loss(class_weights=class_weights, gamma=0.0)
            else:
                loss_fn = None

            if loss_fn is not None:
                # recompile the model with new loss
                self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=float(os.environ.get('TRAIN_LR', '1e-3'))), loss=loss_fn, metrics=[keras.metrics.SparseCategoricalAccuracy(name='sparse_acc')])

        # attach exact match callback
        cb_list.append(ExactMatchCallback(self.model, self.dataset, X_val, y_val, use_sequence=use_sequence))

        # Optional resume from checkpoint to continue training where left off
        resume = os.environ.get('RESUME', '0').lower() in ('1', 'true', 'yes')
        if resume:
            resume_loaded = False
            for fname in ['last_model.keras', 'best_captcha_model.keras', 'last_model.h5', 'best_captcha_model.h5']:
                if os.path.exists(fname):
                    try:
                        print(f"RESUME enabled — loading weights from {fname} to continue training")
                        tmp = keras.models.load_model(fname, custom_objects={
                            'loss': loss, '_loss': _loss,
                            'weighted_sparse_categorical_focal_loss': weighted_sparse_categorical_focal_loss,
                            'WeightedSparseCategoricalFocalLoss': WeightedSparseCategoricalFocalLoss
                        })
                        self.model.set_weights(tmp.get_weights())
                        resume_loaded = True
                        break
                    except Exception as e:
                        print(f"Could not resume from {fname}: {e}")
            if not resume_loaded:
                print("RESUME enabled but no compatible checkpoint found — training will start from scratch")

        history = self.model.fit(
            X_train_final,
            y_train_final,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            verbose=1,
            callbacks=cb_list
        )

        # Optional automatic improvement pass
        auto_improve = os.environ.get('AUTO_IMPROVE', '0').lower() in ('1', 'true', 'yes')
        if auto_improve:
            print("AUTO_IMPROVE enabled — analyzing confusions and fine-tuning on hard examples...")
            conf = analyze_confusions(conf_log='confusion_log.csv', top_n=20)
            top_pairs = conf.get('top_pairs', [])
            # Quick heuristic: if the top predicted character is over threshold, proceed
            total_conf = sum(c for _, c in top_pairs)
            if total_conf > 100:
                # compute class weights and boost for confused true chars
                class_weights = compute_class_weights_from_labels(train_labels, self.dataset)
                adjusted = adjust_class_weights_by_confusions(class_weights, top_pairs, boost_factor=float(os.environ.get('CONF_BOOST', '3.0')), min_count=int(os.environ.get('CONF_MIN', '300')))

                # mine hard examples from training set
                hard_idx = mine_hard_examples(self.model, train_paths, train_labels, self.dataset, max_samples=int(os.environ.get('HARD_MAX', '500')))
                if hard_idx:
                    hard_imgs = [self.dataset.preprocess_image(train_paths[i]) for i in hard_idx]
                    hard_labs = [train_labels[i] for i in hard_idx]
                    # augment hard examples multiple times (HARD_AUG_TIMES)
                    hard_aug_times = int(os.environ.get('HARD_AUG_TIMES', '5'))
                    X_aug_list = []
                    y_aug_list = []
                    for _ in range(hard_aug_times):
                        aug = self.dataset.augment_batch(np.array(hard_imgs))
                        X_aug_list.append(np.array(aug))
                        y_aug_list.append(np.array([[self.dataset.char_to_num[c] for c in lab] for lab in hard_labs], dtype=np.int32))
                    X_aug = np.concatenate(X_aug_list, axis=0)
                    y_aug_seq = np.concatenate(y_aug_list, axis=0)
                    # Duplicate/concatenate
                    X_train_final = np.concatenate([X_train_final, X_aug], axis=0)
                    y_train_final = np.concatenate([y_train_final, y_aug_seq], axis=0)

                    print(f"Fine-tuning on {len(hard_idx)} hard examples (+{len(X_aug)} augmented, times={hard_aug_times})")

                    # Recompile with weighted focal
                    loss_fn = weighted_sparse_categorical_focal_loss(class_weights=adjusted, gamma=float(os.environ.get('FOCAL_GAMMA', '2.0')))
                    self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=float(os.environ.get('FT_LR', '1e-4'))), loss=loss_fn, metrics=[keras.metrics.SparseCategoricalAccuracy(name='sparse_acc')])

                    # Run short fine-tune
                    ft_epochs = int(os.environ.get('FT_EPOCHS', '20'))
                    ft_cb = [tf_callbacks.ModelCheckpoint('best_captcha_model.keras', monitor='val_exact_match', mode='max', save_best_only=True), tf_callbacks.EarlyStopping(monitor='val_exact_match', patience=5, mode='max', restore_best_weights=True)]
                    self.model.fit(X_train_final, y_train_final, batch_size=batch_size, epochs=ft_epochs, validation_data=(X_val, y_val), verbose=1, callbacks=ft_cb)

        # Save final model as a fallback and ensure 'best_captcha_model.keras' exists; also provide h5 fallbacks
        try:
            self.model.save('last_model.keras')
            self.model.save('last_model.h5')
            if not os.path.exists('best_captcha_model.keras'):
                self.model.save('best_captcha_model.keras')
                self.model.save('best_captcha_model.h5')
        except Exception as e:
            print(f"Warning: could not save model: {e}")

        return history
    
    def plot_training_history(self, history, eval_log_path='eval_log.csv'):
        """Eğitim geçmişini görselleştir: loss, per-output accuracy ve eval history (if exists)."""
        # Basic loss & averaged accuracy
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Loss
        axes[0].plot(history.history.get('loss', []), label='Train Loss')
        axes[0].plot(history.history.get('val_loss', []), label='Val Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        # Average per-output accuracy
        acc_keys = sorted([k for k in history.history.keys() if k.startswith('acc_') and not k.startswith('val_')])
        val_acc_keys = sorted([k for k in history.history.keys() if k.startswith('val_') and k.replace('val_', '').startswith('acc_')])
        if acc_keys:
            train_acc = np.mean([history.history[k] for k in acc_keys], axis=0)
            val_acc = np.mean([history.history[k] for k in val_acc_keys], axis=0) if val_acc_keys else None
            axes[1].plot(train_acc, label='Train Accuracy (avg per-output)')
            if val_acc is not None:
                axes[1].plot(val_acc, label='Val Accuracy (avg per-output)')
        else:
            if 'accuracy' in history.history:
                axes[1].plot(history.history['accuracy'], label='Train Accuracy')
                axes[1].plot(history.history['val_accuracy'], label='Val Accuracy')
        axes[1].set_title('Model Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300)
        plt.show()

        # Plot per-output accuracies (each output as separate line)
        if acc_keys:
            plt.figure(figsize=(10, 6))
            for k in acc_keys:
                plt.plot(history.history[k], label=k)
            for k in val_acc_keys:
                plt.plot(history.history[k], label=k)
            plt.title('Per-output accuracies')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('per_output_accuracies.png', dpi=300)
            plt.show()

        # If evaluation log exists, plot eval exact accuracy and per-position over epochs
        if os.path.exists(eval_log_path):
            import csv
            epochs = []
            exact = []
            pos_cols = []
            with open(eval_log_path, 'r', encoding='utf-8') as fh:
                reader = csv.reader(fh)
                header = next(reader)
                # header: epoch,samples,exact_acc,pos_0,...,most_pred_0,...
                pos_indices = [i for i, h in enumerate(header) if h.startswith('pos_')]
                for row in reader:
                    epochs.append(int(row[0]))
                    exact.append(float(row[2]))
                    if not pos_cols:
                        pos_cols = [[] for _ in pos_indices]
                    for j, pi in enumerate(pos_indices):
                        pos_cols[j].append(float(row[pi]))

            # Eval exact accuracy
            plt.figure(figsize=(8, 4))
            plt.plot(epochs, exact, marker='o')
            plt.title('Evaluation exact-match accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Exact-match accuracy (%)')
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('eval_history.png', dpi=300)
            plt.show()

            # Per-position eval plot
            plt.figure(figsize=(10, 6))
            for i, pc in enumerate(pos_cols):
                plt.plot(epochs, pc, marker='o', label=f'pos_{i}')
            plt.title('Per-position eval accuracy over epochs')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('eval_per_position.png', dpi=300)
            plt.show()

# ==================== 4. TEST VE TAHMİN ====================


def predict_with_tta(model, dataset, X, tta=0, beam_width=1):
    """Predict with optional Test-Time Augmentation (TTA). Returns list of predicted strings."""
    if tta is None or int(tta) <= 1:
        preds = model.predict(X, verbose=0)
        pred_texts = []
        for b in range(X.shape[0]):
            s = ''
            if isinstance(preds, list):
                for out in preds:
                    ch = int(np.argmax(out[b]))
                    if ch < len(dataset.characters):
                        s += dataset.characters[ch]
            else:
                # fallback: take argmax along last dim
                for tvec in preds[b]:
                    ch = int(np.argmax(tvec))
                    if ch < len(dataset.characters):
                        s += dataset.characters[ch]
            pred_texts.append(s)
        return pred_texts

    # With TTA: for each sample, create augmented variants and majority-vote per position
    pred_texts = []
    for i in range(X.shape[0]):
        base = X[i:i+1]
        reps = np.repeat(base, int(tta), axis=0)
        try:
            aug_batch = dataset.augment_batch(reps)
        except Exception:
            aug_batch = reps
        preds = model.predict(aug_batch, verbose=0)
        # Collect per-tta predictions
        tta_preds = []
        if isinstance(preds, list):
            # preds is list of arrays, each (tta, num_classes)
            for t in range(preds[0].shape[0]):
                s = ''.join(dataset.characters[int(np.argmax(out[t]))] for out in preds)
                tta_preds.append(s)
        else:
            for t in range(preds.shape[0]):
                idxs = np.argmax(preds[t], axis=-1)
                s = ''.join(dataset.num_to_char[int(x)] for x in idxs)
                tta_preds.append(s)
        # majority vote per position
        if not tta_preds:
            pred_texts.append('')
            continue
        max_len = max(len(s) for s in tta_preds)
        chosen = ''
        for p in range(max_len):
            counter = Counter()
            for s in tta_preds:
                if p < len(s):
                    counter[s[p]] += 1
            if counter:
                chosen += counter.most_common(1)[0][0]
        pred_texts.append(chosen)
    return pred_texts


def quick_evaluate(model, dataset, image_paths, labels, num_samples=50, epoch=None, eval_log_path='eval_log.csv'):
    """Quick evaluation that runs model.predict on a random subset and returns detailed metrics.

    Returns a dict with 'exact_acc' and 'pos_accs' and prints examples. If `epoch` is provided the result is appended to `eval_log.csv`.
    """
    tta = int(os.environ.get('TTA', '0'))
    if num_samples > len(image_paths):
        num_samples = len(image_paths)
    idxs = np.random.choice(len(image_paths), num_samples, replace=False)

    # prepare batch
    X = []
    y_true = []
    for i in idxs:
        X.append(dataset.preprocess_image(image_paths[i]))
        y_true.append(labels[i])
    X = np.array(X)

    pred_texts = predict_with_tta(model, dataset, X, tta=tta)
    # Exact match
    correct = sum(1 for p, t in zip(pred_texts, y_true) if p == t)
    exact_acc = correct / len(y_true) * 100
    print(f"Quick eval on {len(y_true)} samples: {exact_acc:.2f}% exact-match accuracy")

    # Per-position accuracy
    max_len = max(len(t) for t in y_true)
    pos_total = [0] * max_len
    pos_correct = [0] * max_len
    pos_counters = [Counter() for _ in range(max_len)]

    for p, t in zip(pred_texts, y_true):
        for i in range(max_len):
            pos_total[i] += 1
            pred_char = p[i] if i < len(p) else None
            true_char = t[i] if i < len(t) else None
            if pred_char == true_char and true_char is not None:
                pos_correct[i] += 1
            if pred_char is not None:
                pos_counters[i][pred_char] += 1

    pos_accs = [pos_correct[i] / pos_total[i] * 100 for i in range(max_len)]

    # print a few examples
    for i in range(min(5, len(y_true))):
        print(f"{i+1}. True: {y_true[i]}  Pred: {pred_texts[i]}")

    # If epoch provided, append row to eval_log.csv
    if epoch is not None:
        header = ['epoch', 'samples', 'exact_acc'] + [f'pos_{i}' for i in range(max_len)] + [f'most_pred_{i}' for i in range(max_len)]
        exists = os.path.exists(eval_log_path)
        with open(eval_log_path, 'a', encoding='utf-8') as fh:
            if not exists:
                fh.write(','.join(header) + '\n')
            row = [str(epoch), str(len(y_true)), f"{exact_acc:.4f}"]
            for a in pos_accs:
                row.append(f"{a:.4f}")
            for c in pos_counters:
                row.append(c.most_common(1)[0][0] if c else '')
            fh.write(','.join(row) + '\n')

    return {'exact_acc': exact_acc, 'pos_accs': pos_accs, 'examples': pred_texts[:5]}


# ------------------ Diagnostics & Targeted Improvements ------------------

def analyze_confusions(eval_log='eval_log.csv', conf_log='confusion_log.csv', top_n=10):
    """Analyze confusion_log.csv and print top confusion pairs and per-position issues."""
    if not os.path.exists(conf_log):
        print(f"No confusion log found at {conf_log}")
        return {}

    pairs = Counter()
    pos_counts = {}
    with open(conf_log, 'r', encoding='utf-8') as fh:
        next(fh)  # header
        for line in fh:
            parts = line.strip().split(',')
            if len(parts) < 5:
                continue
            epoch, pos, true_ch, pred_ch, cnt = parts
            pos = int(pos)
            cnt = int(cnt) if cnt else 0
            key = (true_ch, pred_ch)
            pairs[key] += cnt
            pos_counts.setdefault(pos, Counter())[key] += cnt

    top_pairs = pairs.most_common(top_n)
    print("Top confusion pairs (true -> pred):")
    for (t, p), c in top_pairs:
        print(f"  {t} -> {p}: {c}")

    print("\nPer-position top confusions:")
    for pos, ctr in pos_counts.items():
        top = ctr.most_common(5)
        print(f" Pos {pos}: ")
        for (t, p), c in top:
            print(f"    {t} -> {p}: {c}")

    return {'top_pairs': top_pairs, 'pos_counts': pos_counts}


def compute_class_weights_from_labels(labels, dataset):
    """Compute inverse-frequency class weights for characters from a list of string labels."""
    counts = Counter()
    for label in labels:
        for ch in label:
            counts[ch] += 1
    total = sum(counts.values())
    weights = {dataset.char_to_num[ch]: total / (counts[ch] * len(dataset.characters)) for ch in counts}
    # ensure all classes present
    for i in range(len(dataset.characters)):
        if i not in weights:
            weights[i] = 1.0
    return weights


@tf.keras.utils.register_keras_serializable(package='captcha_solver')
def loss(y_true, y_pred, eps=1e-7):
    """Fallback serializable loss used to allow loading older saved models that referenced 'loss'.

    This implements a plain sparse-categorical cross-entropy computed from probabilities and is
    intentionally simple and serializable so Keras can find it during deserialization.
    """
    y_true = tf.cast(y_true, tf.int32)
    y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)

    # one-hot and probability of true class
    y_true_one_hot = tf.one_hot(y_true, depth=tf.shape(y_pred)[-1])  # (b, t, c)
    p_t = tf.reduce_sum(y_pred * y_true_one_hot, axis=-1)  # (b, t)

    ce = -tf.math.log(p_t + 1e-7)
    return tf.reduce_mean(ce)


@tf.keras.utils.register_keras_serializable(package='captcha_solver')
class WeightedSparseCategoricalFocalLoss(tf.keras.losses.Loss):
    """Serializable loss class combining class weights and focal term for sparse categorical.

    Stores weights (as a mapping) and serializes config for Keras to restore later.
    """
    def __init__(self, class_weights=None, gamma=2.0, eps=1e-7, reduction='sum_over_batch_size', name='weighted_sparse_categorical_focal_loss'):
        # Accept 'reduction' to be Keras-compatible during deserialization
        # Normalize Reduction enum to expected string values if necessary
        if isinstance(reduction, tf.keras.losses.Reduction):
            reduction = reduction.name.lower()
        super().__init__(reduction=reduction, name=name)
        # normalize class_weights to a list if provided
        if class_weights:
            # allow both dict and list-like inputs
            if isinstance(class_weights, dict):
                max_idx = max(int(k) for k in class_weights.keys())
                self.class_weights = [float(class_weights.get(i, 1.0)) for i in range(max_idx + 1)]
            else:
                self.class_weights = [float(x) for x in class_weights]
        else:
            self.class_weights = None
        self.gamma = float(gamma)
        self.eps = float(eps)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_pred = tf.clip_by_value(y_pred, self.eps, 1.0 - self.eps)

        y_true_one_hot = tf.one_hot(y_true, depth=tf.shape(y_pred)[-1])  # (b, t, c)
        p_t = tf.reduce_sum(y_pred * y_true_one_hot, axis=-1)  # (b, t)

        focal = (1.0 - p_t) ** self.gamma

        if self.class_weights:
            weights_vect = tf.constant(self.class_weights, dtype=tf.float32)
            w = tf.gather(weights_vect, y_true)
        else:
            w = 1.0

        ce = -tf.math.log(p_t + 1e-12)
        loss_val = w * focal * ce
        return tf.reduce_mean(loss_val)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'class_weights': {i: float(w) for i, w in enumerate(self.class_weights)} if self.class_weights else None,
                    'gamma': self.gamma,
                    'eps': self.eps})
        return cfg


def weighted_sparse_categorical_focal_loss(class_weights=None, gamma=2.0, eps=1e-7):
    """Factory to make a serializable WeightedSparseCategoricalFocalLoss instance."""
    return WeightedSparseCategoricalFocalLoss(class_weights=class_weights, gamma=gamma, eps=eps)


@tf.keras.utils.register_keras_serializable(package='captcha_solver')
def _loss(y_true, y_pred, eps=1e-7):
    """Compatibility shim for older saved models that referenced an inner function named '_loss'.

    Implemented as a plain sparse categorical negative-log-likelihood so deserialization succeeds.
    """
    y_true = tf.cast(y_true, tf.int32)
    y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    y_true_one_hot = tf.one_hot(y_true, depth=tf.shape(y_pred)[-1])
    p_t = tf.reduce_sum(y_pred * y_true_one_hot, axis=-1)
    ce = -tf.math.log(p_t + 1e-12)
    return tf.reduce_mean(ce)


def targeted_augment_samples(image_paths, labels, dataset, confusion_pairs, times=None):
    """For each (true,pred) confusion pair, duplicate and augment samples whose true==true_char to emphasize them.

    If `times` is None, it is read from the environment variable TARGETED_AUG_TIMES (default 10).
    """
    if times is None:
        times = int(os.environ.get('TARGETED_AUG_TIMES', '10'))
    if not confusion_pairs:
        return [], []
    add_images = []
    add_labels = []
    # Build mapping from char -> list of indices
    idx_map = {}
    for i, lab in enumerate(labels):
        for ch in set(lab):
            idx_map.setdefault(ch, []).append(i)

    for (t, p), cnt in confusion_pairs:
        # find some indices with true char t
        if t == '':
            continue
        indices = idx_map.get(t, [])[:min(50, len(idx_map.get(t, [])))]
        for idx in indices:
            img = dataset.preprocess_image(image_paths[idx])
            # generate 'times' augmented versions
            batch = np.expand_dims(img, axis=0)
            aug = dataset.augment_batch(batch)
            for k in range(min(times, len(aug))):
                add_images.append(aug[k])
                add_labels.append(labels[idx])
    return add_images, add_labels


def verify_dataset_usage(train_paths, eval_paths, X_train_final=None, y_train_final=None):
    """Print dataset coverage and whether all samples are included in the training split (before augmentation)."""
    total = len(train_paths) + len(eval_paths)
    print(f"Total original samples: {total}")
    print(f"Train split size: {len(train_paths)} | Eval (held-out) size: {len(eval_paths)}")
    if X_train_final is not None:
        print(f"Final X_train shape: {X_train_final.shape}")
    if y_train_final is not None:
        try:
            print('y_train summary:', {k: v.shape for k, v in y_train_final.items()} )
        except Exception:
            print('y_train provided (sequence)')
    return True


def adjust_class_weights_by_confusions(class_weights, conf_pairs, boost_factor=3.0, min_count=300):
    """Increase weights for true classes that appear often in confusion pairs (e.g., true->most_pred).

    class_weights: dict idx -> weight
    conf_pairs: list of ((true,pred), count)
    returns new_weights dict
    """
    new_w = class_weights.copy()
    for (t, p), cnt in conf_pairs:
        if not t or cnt < min_count:
            continue
        idx = None
        try:
            idx = int(t) if t.isdigit() else None
        except Exception:
            idx = None
        # find index via dataset mapping by searching in dataset.characters
        for i, ch in enumerate(list(string.digits + string.ascii_lowercase)):
            if ch == t:
                idx = i
                break
        if idx is not None:
            new_w[idx] = float(new_w.get(idx, 1.0)) * boost_factor
            print(f"Boosting weight for '{t}' (idx={idx}) by factor {boost_factor}")
    return new_w


def mine_hard_examples(model, image_paths, labels, dataset, max_samples=500):
    """Run model inference over provided images and return list of indices where prediction != true label (hard examples)."""
    hard_indices = []
    batch = []
    paths = []
    for i, p in enumerate(image_paths):
        batch.append(dataset.preprocess_image(p))
        paths.append(p)
        if len(batch) == 128 or i == len(image_paths)-1:
            Xb = np.array(batch)
            preds = model.predict(Xb, verbose=0)
            # handle sequence outputs
            for j in range(Xb.shape[0]):
                if isinstance(preds, list):
                    s = ''.join(dataset.characters[int(np.argmax(out[j]))] for out in preds)
                else:
                    idxs = np.argmax(preds[j], axis=-1)
                    s = ''.join(dataset.num_to_char[int(x)] for x in idxs)
                true = labels[i - (len(batch)-1) + j]
                if s != true:
                    hard_indices.append(i - (len(batch)-1) + j)
            batch = []
            paths = []
            if len(hard_indices) >= max_samples:
                break
    print(f"Found {len(hard_indices)} hard examples")
    return hard_indices


class CaptchaPredictor:
    """CAPTCHA tahmin edici"""
    
    def __init__(self, model_path, dataset, beam_width=None):
        self.dataset = dataset
        self.beam_width = beam_width if beam_width is not None else int(os.environ.get('BEAM_WIDTH', '1'))
        self.tta = int(os.environ.get('TTA', '0'))
        
        # Modeli yükle
        self.model = keras.models.load_model(
            model_path,
            custom_objects={
                'ctc_loss': self.ctc_loss,
                'accuracy': self.accuracy_metric,
                'loss': loss,
                '_loss': _loss,
                'weighted_sparse_categorical_focal_loss': weighted_sparse_categorical_focal_loss,
                'WeightedSparseCategoricalFocalLoss': WeightedSparseCategoricalFocalLoss
            }
        )
        
    def ctc_loss(self, y_true, y_pred):
        # CTC loss fonksiyonu
        batch_size = tf.shape(y_pred)[0]
        input_length = tf.shape(y_pred)[1]
        label_length = tf.shape(y_true)[1]
        
        loss = tf.keras.backend.ctc_batch_cost(
            y_true, y_pred, 
            tf.ones([batch_size, 1]) * input_length,
            tf.ones([batch_size, 1]) * label_length
        )
        return loss
    
    def accuracy_metric(self, y_true, y_pred):
        # Accuracy metrik
        input_length = tf.ones(tf.shape(y_pred)[0], dtype="int32") * tf.shape(y_pred)[1]
        decoded, _ = tf.keras.backend.ctc_decode(
            y_pred, 
            input_length, 
            greedy=True
        )
        
        # String karşılaştırma
        y_true_str = tf.strings.reduce_join(
            tf.strings.as_string(y_true), axis=1, separator=""
        )
        y_pred_str = tf.strings.reduce_join(
            tf.strings.as_string(decoded[0]), axis=1, separator=""
        )
        
        accuracy = tf.reduce_mean(
            tf.cast(tf.equal(y_true_str, y_pred_str), tf.float32)
        )
        return accuracy
    
    def predict(self, image_path):
        """Tek bir CAPTCHA tahmini"""
        # Görseli hazırla
        img = self.dataset.preprocess_image(image_path)
        img_batch = np.expand_dims(img, axis=0)
        
        # Optionally use TTA via predict_with_tta helper
        tta = self.tta if hasattr(self, 'tta') else int(os.environ.get('TTA', '0'))
        preds = predict_with_tta(self.model, self.dataset, img_batch, tta=tta)
        return preds[0] if preds else ''
    
    def evaluate(self, test_paths, test_labels, num_samples=None):
        """Modeli değerlendir"""
        if num_samples:
            indices = np.random.choice(len(test_paths), num_samples, replace=False)
            test_paths = [test_paths[i] for i in indices]
            test_labels = [test_labels[i] for i in indices]
        
        correct = 0
        total = len(test_paths)
        
        print("\n" + "="*50)
        print("MODEL DEĞERLENDİRME")
        print("="*50)
        
        pos_counters = [Counter() for _ in range(5)]
        pos_total = [0] * 5
        pos_correct = [0] * 5

        for i, (img_path, true_label) in enumerate(zip(test_paths, test_labels)):
            # Tahmin et
            pred_label = self.predict(img_path)

            # Karşılaştır
            if pred_label == true_label:
                correct += 1
                print(f"✓ {i+1:3d}. Doğru: {true_label} -> {pred_label}")
            else:
                print(f"✗ {i+1:3d}. Yanlış: {true_label} -> {pred_label}")

            # per-position stats
            for j in range(5):
                pos_total[j] += 1
                true_ch = true_label[j] if j < len(true_label) else None
                pred_ch = pred_label[j] if j < len(pred_label) else None
                if pred_ch is not None:
                    pos_counters[j][pred_ch] += 1
                if true_ch is not None and pred_ch == true_ch:
                    pos_correct[j] += 1

            if i >= 20:  # İlk 20 örneği göster
                print("...")
                break

        accuracy = correct / total * 100
        print("="*50)
        print(f"Toplam Test: {total}")
        print(f"Doğru Tahmin: {correct}")
        print(f"Doğruluk: {accuracy:.2f}%")

        # Print per-position accuracy and most common pred
        print("Per-position accuracy and most common predictions:")
        for j in range(5):
            acc_j = pos_correct[j] / pos_total[j] * 100 if pos_total[j] else 0.0
            top_pred = pos_counters[j].most_common(1)[0][0] if pos_counters[j] else None
            print(f"  Pos {j}: {acc_j:.2f}% (most common: {top_pred})")

        print("="*50)
        
        return accuracy

# ==================== 5. ANA UYGULAMA ====================

def main():
    print("CAPTCHA SOLVER AI - EĞİTİM UYGULAMASI")
    print("="*60)
    
    # 1. Dataset'i hazırla
    print("\n1. DATASET HAZIRLANIYOR...")
    dataset = CaptchaDataset(
        dataset_path="samples",  # Dataset klasörünüzün yolu
        img_height=50,
        img_width=200
    )
    
    # Dataset'i yükle
    image_paths, labels = dataset.load_dataset()
    
    if len(image_paths) == 0:
        print("HATA: Dataset bulunamadı!")
        print("Lütfen 'samples' klasörüne CAPTCHA görsellerini koyun")
        print("Veya Kaggle'dan dataset indirin: https://www.kaggle.com/fournierp/captcha-version-2-images")
        return
    
    # 2. Modeli oluştur
    print("\n2. MODEL OLUŞTURULUYOR...")
    model_builder = CaptchaSolverModel(
        num_chars=len(dataset.characters),
        max_length=5,
        img_height=50,
        img_width=200
    )
    
    use_sequence = os.environ.get('USE_SEQUENCE', '0').lower() in ('1', 'true', 'yes')
    model = model_builder.build_model(use_sequence=use_sequence)
    model = model_builder.compile_model(model)
    
    model.summary()
    
    # Prepare train/test split for proper training and baseline evaluation
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        image_paths, labels, test_size=0.1, random_state=42
    )

    # Baseline quick evaluation (before training)
    print("\nBASELINE EVALUATION (Ön eğitim)")
    test_samples = int(os.environ.get('TEST_SAMPLES', '50'))
    baseline_res = quick_evaluate(model, dataset, test_paths, test_labels, num_samples=test_samples)
    baseline_acc = baseline_res['exact_acc'] if isinstance(baseline_res, dict) else baseline_res

    # 3. Modeli eğit
    print("\n3. MODEL EĞİTİLİYOR...")
    trainer = CaptchaTrainer(dataset, model)
    
    # Allow quick overrides for verification via environment variables
    batch_size_env = int(os.environ.get("TRAIN_BATCH_SIZE", "16"))
    epochs_env = int(os.environ.get("TRAIN_EPOCHS", "10"))
    augment_env = os.environ.get("AUGMENT", "0").lower() in ("1", "true", "yes")

    history = trainer.train(
        train_paths=train_paths,
        train_labels=train_labels,
        batch_size=batch_size_env,  # RAM'e göre ayarlayın
        epochs=epochs_env,
        augment=augment_env
    )

    # Post-training quick evaluation
    print("\nPOST-TRAINING QUICK EVALUATION")
    post_res = quick_evaluate(model, dataset, test_paths, test_labels, num_samples=test_samples)
    post_acc = post_res['exact_acc'] if isinstance(post_res, dict) else post_res
    print(f"Baseline: {baseline_acc:.2f}% -> After training: {post_acc:.2f}% (Δ {post_acc-baseline_acc:.2f}%)")

    # 4. Eğitim geçmişini görselleştir
    print("\n4. EĞİTİM GEÇMİŞİ GÖRSELLEŞTİRİLİYOR...")
    trainer.plot_training_history(history)
    
    # 5. Modeli test et
    print("\n5. MODEL TEST EDİLİYOR...")
    
    # Load the best model (prefer native .keras; fall back to h5)
    model_path = None
    if os.path.exists("best_captcha_model.keras"):
        model_path = "best_captcha_model.keras"
    elif os.path.exists("last_model.keras"):
        model_path = "last_model.keras"
    elif os.path.exists("best_captcha_model.h5"):
        model_path = "best_captcha_model.h5"
    elif os.path.exists("last_model.h5"):
        model_path = "last_model.h5"

    if model_path is not None:
        predictor = CaptchaPredictor(model_path, dataset)
        
        # Train/Test split
        train_paths, test_paths, train_labels, test_labels = train_test_split(
            image_paths, labels, test_size=0.1, random_state=42
        )
        
        # Modeli değerlendir (küçük bir hızlı kontrol)
        accuracy = predictor.evaluate(test_paths, test_labels, num_samples=100)
        
        # 6. Örnek tahminler
        print("\n6. ÖRNEK TAHMİNLER")
        print("-" * 40)
        
        for i in range(5):
            # Rastgele bir test görseli seç
            idx = random.randint(0, len(test_paths)-1)
            img_path = test_paths[idx]
            true_label = test_labels[idx]
            
            # Tahmin et
            pred_label = predictor.predict(img_path)
            
            # Sonucu göster
            status = "✓" if pred_label == true_label else "✗"
            print(f"{status} Gerçek: {true_label} -> Tahmin: {pred_label}")
    
    print("\n" + "="*60)
    print("EĞİTİM TAMAMLANDI!")
    print("="*60)

# ==================== 6. KULLANIM KILAVUZU ====================

def usage_guide():
    """Kullanım kılavuzu"""
    print("\n" + "="*60)
    print("KULLANIM KILAVUZU")
    print("="*60)
    print("\n1. GEREKSİNİMLERİ YÜKLEYİN:")
    print("   pip install tensorflow opencv-python numpy matplotlib scikit-learn")
    
    print("\n2. DATASET İNDİRİN:")
    print("   Kaggle: https://www.kaggle.com/fournierp/captcha-version-2-images")
    print("   Veya: https://www.kaggle.com/datasets/parsasam/captcha-dataset")
    
    print("\n3. DATASET YAPISI:")
    print("   proje_klasoru/")
    print("   ├── captcha_solver.py (bu dosya)")
    print("   └── samples/")
    print("       ├── 2b3c4.png")
    print("       ├── 3d4e5.png")
    print("       └── ...")
    
    print("\n4. ÇALIŞTIRMA:")
    print("   python captcha_solver.py")
    
    print("\n5. TEST İÇİN YENİ CAPTCHA:")
    print("""
    # Yeni CAPTCHA test etmek için:
    predictor = CaptchaPredictor("best_captcha_model.keras", dataset)
    prediction = predictor.predict("yeni_captcha.png")
    print(f"Tahmin: {prediction}")
    """)
    
    print("="*60)

    def plot_from_logs(training_log='training_log.csv', eval_log='eval_log.csv'):
        """Plot training CSV log and evaluation log if present."""
        import csv
        import os
        # Training log parsing
        if os.path.exists(training_log):
            with open(training_log, 'r', encoding='utf-8') as fh:
                reader = csv.reader(fh)
                header = next(reader)
                cols = {h: [] for h in header}
                for row in reader:
                    for h, v in zip(header, row):
                        try:
                            cols[h].append(float(v))
                        except Exception:
                            cols[h].append(v)

            # Loss from CSV
            plt.figure(figsize=(8, 4))
            if 'loss' in cols:
                plt.plot(cols['loss'], label='loss')
            if 'val_loss' in cols:
                plt.plot(cols['val_loss'], label='val_loss')
            plt.title('Loss from training_log.csv')
            plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig('training_loss_from_csv.png', dpi=300); plt.show()

            # Per-output acc from CSV
            acc_keys = [k for k in header if k.startswith('acc_')]
            if acc_keys:
                plt.figure(figsize=(10, 6))
                for k in acc_keys:
                    plt.plot(cols[k], label=k)
                val_acc_keys = [k for k in header if k.startswith('val_acc_')]
                for k in val_acc_keys:
                    plt.plot(cols[k], label=k)
                plt.title('Per-output acc (from CSV)')
                plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig('training_acc_from_csv.png', dpi=300); plt.show()

        # Eval log notice
        if os.path.exists(eval_log):
            print('Eval log found: you can inspect eval_log.csv or use trainer.plot_training_history(history) to include eval plots.')

# ==================== 7. YENİ CAPTCHA TEST FONKSİYONU ====================

def test_single_captcha():
    """Tek bir CAPTCHA'yı test et"""
    print("\nYENİ CAPTCHA TESTİ")
    print("-" * 40)

    # Dataset ve modeli yükle
    dataset = CaptchaDataset()
    image_paths, labels = dataset.load_dataset()

    if len(image_paths) == 0:
        print("Dataset bulunamadı!")
        return

    # Modeli yükle (prefer .keras, fallback to h5)
    model_path = None
    if os.path.exists("best_captcha_model.keras"):
        model_path = "best_captcha_model.keras"
    elif os.path.exists("last_model.keras"):
        model_path = "last_model.keras"
    elif os.path.exists("best_captcha_model.h5"):
        model_path = "best_captcha_model.h5"
    elif os.path.exists("last_model.h5"):
        model_path = "last_model.h5"

    if model_path is None:
        print("Model bulunamadı! Lütfen önce eğitin.")
        return

    predictor = CaptchaPredictor(model_path, dataset)

    # Rastgele bir captcha seç
    idx = random.randint(0, len(image_paths)-1)
    img_path = image_paths[idx]
    true_label = labels[idx]

    # Görseli göster
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(6, 2))
    plt.imshow(img_rgb)
    plt.title(f"Gerçek: {true_label}")
    plt.axis('off')
    plt.show()

    # Tahmin et
    pred_label = predictor.predict(img_path)

    print(f"📷 Görsel: {Path(img_path).name}")
    print(f"✅ Gerçek CAPTCHA: {true_label}")
    print(f"🤖 AI Tahmini: {pred_label}")
    print(f"🎯 Sonuç: {'DOĞRU' if pred_label == true_label else 'YANLIŞ'}")

    return pred_label == true_label

# ==================== 8. ANA ÇALIŞTIRICI ====================

if __name__ == "__main__":
    import sys
    
    print("\nCAPTCHA SOLVER AI - v1.0")
    print("Eğitim Amaçlı Kullanım İçin")
    print("="*60)
    
    # Argüman kontrolü
    if len(sys.argv) > 1:
        if sys.argv[1] == "--train":
            main()
        elif sys.argv[1] == "--test":
            test_single_captcha()
        elif sys.argv[1] == "--help":
            usage_guide()
        else:
            print(f"Bilinmeyen argüman: {sys.argv[1]}")
            print("Kullanım: python captcha_solver.py [--train|--test|--help]")
    else:
        # Varsayılan: interaktif mod
        print("\nSeçenekler:")
        print("1. Modeli eğit (--train)")
        print("2. Tek CAPTCHA test et (--test)")
        print("3. Yardım (--help)")
        
        choice = input("\nSeçiminiz (1/2/3): ").strip()
        
        if choice == "1":
            main()
        elif choice == "2":
            test_single_captcha()
        elif choice == "3":
            usage_guide()
        else:
            print("Geçersiz seçim!")