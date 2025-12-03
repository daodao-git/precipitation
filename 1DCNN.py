import os
import re
import random
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({
    'font.size': 18,           # 全局字体大小
    'axes.titlesize': 18,      # 标题字体大小
    'axes.labelsize': 16,      # 坐标轴标签字体大小
    'xtick.labelsize': 15,     # X轴刻度字体大小
    'ytick.labelsize': 15,     # Y轴刻度字体大小
    'legend.fontsize': 18,     # 图例字体大小
    'figure.titlesize': 18     # 图像总标题大小
})
# ===================== 1. 配置区域 =====================

class Config:
    # 数据路径（修改成你自己的目录）
    data_dir = r"./120GHz"   # <--- 这里改成你的 Excel 文件夹路径
    frequency_tag = "120GHz"             # 用于过滤文件名中的频率标记

    # 时间窗口设置
    dt_seconds = 0.05       # 采样间隔 (秒)，与你生成数据的脚本保持一致
    window_seconds = 10.0   # 每个样本的时间窗口长度 (秒)
    stride_seconds = 5.0    # 窗口滑动步长 (秒)

    # 训练相关
    batch_size = 64
    num_epochs = 30
    learning_rate = 1e-3

    # 数据集划分比例
    train_ratio = 0.7
    val_ratio = 0.15        # 剩下 0.15 为 test

    # 随机种子
    seed = 2025


cfg = Config()


# ===================== 2. 工具函数 =====================

def set_seed(seed: int = 2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_rain_rate_from_filename(filename: str) -> float:
    """
    从文件名中解析雨强 R，假定格式类似：
    rain_rician_120GHz_R1.5_L41.5m_300s.xlsx
    """
    match = re.search(r"_R([0-9]+(?:\.[0-9]+)?)_", filename)
    if not match:
        raise ValueError(f"无法从文件名中解析雨强: {filename}")
    return float(match.group(1))


def create_windows(signal: np.ndarray, window_size: int, stride: int) -> List[np.ndarray]:
    """
    将一维序列按给定窗口大小和步长切成多个片段。
    返回形如 [window1, window2, ...]，每个 window 是长度为 window_size 的 1D array。
    """
    windows = []
    n = len(signal)
    for start in range(0, n - window_size + 1, stride):
        end = start + window_size
        windows.append(signal[start:end])
    return windows


# ===================== 3. 数据加载与预处理 =====================

def load_all_windows_from_dir(cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """
    从指定目录读取所有 Excel 文件，将 Prx_dBm 序列切成时间窗口，构建特征矩阵 X 和标签 y。

    返回:
        X: ndarray, 形状 (N_samples, window_size)
        y: ndarray, 形状 (N_samples,)
    """
    window_size = int(cfg.window_seconds / cfg.dt_seconds)
    stride = int(cfg.stride_seconds / cfg.dt_seconds)

    X_list: List[np.ndarray] = []
    y_list: List[float] = []

    for fname in os.listdir(cfg.data_dir):
        if not fname.lower().endswith(".xlsx"):
            continue
        if cfg.frequency_tag not in fname:
            # 如果将来有多频数据，可以在这里按需过滤
            continue

        filepath = os.path.join(cfg.data_dir, fname)
        try:
            R = parse_rain_rate_from_filename(fname)
        except ValueError:
            print(f"[warning] 跳过无法解析雨强的文件: {fname}")
            continue

        df = pd.read_excel(filepath)
        if "Prx_dBm" not in df.columns:
            raise KeyError(f"文件 {fname} 中找不到 'Prx_dBm' 列，实际列名: {df.columns}")

        prx = df["Prx_dBm"].to_numpy(dtype=np.float32)

        # 生成窗口
        windows = create_windows(prx, window_size, stride)
        if not windows:
            print(f"[warning] 文件 {fname} 长度不足以切出一个窗口，已跳过")
            continue

        X_list.extend(windows)
        y_list.extend([R] * len(windows))

    if not X_list:
        raise RuntimeError("未从目录中读取到任何有效样本，请检查路径和文件命名。")

    X = np.stack(X_list, axis=0)  # (N, window_size)
    y = np.array(y_list, dtype=np.float32)  # (N,)

    # 全局标准化
    mean = X.mean()
    std = X.std()
    X_norm = (X - mean) / (std + 1e-8)

    print(f"[info] 加载完成: 样本数={X.shape[0]}, 每个样本长度={X.shape[1]}")
    print(f"[info] Prx_dBm 全局均值={mean:.4f}, 标准差={std:.4f}")

    return X_norm, y


# ===================== 4. PyTorch 数据集与模型 =====================

class RainDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        # X: (N, L), y: (N,)
        self.X = torch.from_numpy(X).float()  # (N, L)
        self.y = torch.from_numpy(y).float()  # (N,)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        # 增加 channel 维度，变成 (C=1, L)
        x = self.X[idx].unsqueeze(0)
        y = self.y[idx]
        return x, y


class CNNRegressor(nn.Module):
    def __init__(self, in_channels: int, seq_len: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # 输出: (B, 128, 1)
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),             # (B, 128)
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (B, C, L)
        feat = self.features(x)
        out = self.regressor(feat)
        return out.squeeze(-1)  # (B,)


# ===================== 5. 训练与评估流程 =====================

def split_dataset(X: np.ndarray, y: np.ndarray, cfg: Config):
    """根据配置将数据划分为 train/val/test 三部分。"""
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)

    train_end = int(n_samples * cfg.train_ratio)
    val_end = int(n_samples * (cfg.train_ratio + cfg.val_ratio))

    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]

    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]
    X_test, y_test = X[idx_test], y[idx_test]

    print(f"[info] 数据划分: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def train_and_evaluate(cfg: Config):
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] 使用设备: {device}")

    # ---- 1) 加载并预处理数据 ----
    X, y = load_all_windows_from_dir(cfg)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(X, y, cfg)

    train_dataset = RainDataset(X_train, y_train)
    val_dataset = RainDataset(X_val, y_val)
    test_dataset = RainDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False)

    # ---- 2) 定义模型与优化器 ----
    seq_len = X.shape[1]
    model = CNNRegressor(in_channels=1, seq_len=seq_len).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    best_val_loss = float("inf")
    train_losses = []
    val_losses = []

    # ---- 3) 训练循环 ----
    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        epoch_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)   # (B, 1, L)
            batch_y = batch_y.to(device)   # (B,)

            optimizer.zero_grad()
            preds = model(batch_x)         # (B,)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item() * batch_x.size(0)

        epoch_train_loss /= len(train_dataset)
        train_losses.append(epoch_train_loss)

        # 验证
        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                epoch_val_loss += loss.item() * batch_x.size(0)

        epoch_val_loss /= len(val_dataset)
        val_losses.append(epoch_val_loss)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), "best_cnn_regressor.pth")

        print(f"Epoch [{epoch:03d}/{cfg.num_epochs}] "
              f"Train Loss: {epoch_train_loss:.4f}  Val Loss: {epoch_val_loss:.4f}")

    # ---- 4) 可视化训练曲线 ----
    plt.figure()
    plt.plot(range(1, cfg.num_epochs + 1), train_losses, label="Train Loss")
    plt.plot(range(1, cfg.num_epochs + 1), val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (mm/h^2)")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=200)
    # plt.show()

    # ---- 5) 在测试集上评估并可视化预测效果 ----
    model.load_state_dict(torch.load("best_cnn_regressor.pth", map_location=device))
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            preds = model(batch_x)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(batch_y.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # 计算指标
    mse = np.mean((all_preds - all_targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(all_preds - all_targets))
    print(f"[test] RMSE = {rmse:.4f} mm/h, MAE = {mae:.4f} mm/h")

    # 散点图: 真实 R vs 预测 R
    plt.figure()
    plt.scatter(all_targets, all_preds, alpha=0.5, s=10)
    min_val = min(all_targets.min(), all_preds.min())
    max_val = max(all_targets.max(), all_preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], label="Ideal")
    plt.xlabel("True R (mm/h)")
    plt.ylabel("Predicted R (mm/h)")
    plt.title("Rain Rate Estimation (Test Set)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("R_true_vs_pred.png", dpi=200)
    # plt.show()

    # 误差直方图
    errors = all_preds - all_targets
    plt.figure()
    plt.hist(errors, bins=40)
    plt.xlabel("误差 (mm/h)")
    plt.ylabel("数目")
    plt.title("误差直方图（测试集）")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("error_histogram.png", dpi=200)
    # plt.show()


if __name__ == "__main__":
    train_and_evaluate(cfg)
