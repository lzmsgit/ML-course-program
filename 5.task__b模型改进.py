"""
 task_B_8h_16h 多步预测改进版
"""
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import warnings

warnings.filterwarnings("ignore")

# ===================== 全局配置 =====================
HIS_LEN = 8
PRED_LEN = 16
BATCH_SIZE = 64
EPOCHS = 50
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 文件路径
TRAIN_PATH = "train_data.parquet"
VAL_PATH = "val_data.parquet"
TEST_PATH = "test_data.parquet"
SCALER_PATH = "std_scaler.joblib"
TIME_COL = "Timestamp"
TARGET = "SpeedAvg_100m"


# ===================== 1. 加载数据 =====================
def load_split_data():
    train = pd.read_parquet(TRAIN_PATH)
    val = pd.read_parquet(VAL_PATH)
    test = pd.read_parquet(TEST_PATH)
    scaler = joblib.load(SCALER_PATH)
    feat_cols = [c for c in train.columns if c not in [TIME_COL, TARGET]]

    def split_x_y(df):
        X = df[feat_cols].values
        y = df[TARGET].values.reshape(-1, 1)
        return X, y

    X_train, y_train = split_x_y(train)
    X_val, y_val = split_x_y(val)
    X_test, y_test = split_x_y(test)
    feat_dim = len(feat_cols)

    # 目标变量缩放参数
    y_all = np.concatenate([y_train, y_val, y_test])
    t_mean = y_all.mean()
    t_std = y_all.std()
    return X_train, y_train, X_val, y_val, X_test, y_test, feat_dim, t_mean, t_std


def inverse_target(y_norm, mean, std):
    return y_norm * std + mean


# ===================== 2. 构造时序样本 =====================
def create_seq(X, y, his_len, pred_len):
    seq_x, seq_y = [], []
    total = len(X)
    for i in range(his_len, total - pred_len + 1):
        seq_x.append(X[i - his_len:i, :])
        seq_y.append(y[i:i + pred_len, 0])
    return np.array(seq_x), np.array(seq_y)


class WindSeqDataset(Dataset):
    def __init__(self, x_arr, y_arr):
        self.x = torch.from_numpy(x_arr).float()
        self.y = torch.from_numpy(y_arr).float()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ===================== 3. 位置编码（Transformer用） =====================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x


# ===================== 4. 改进的多步预测模型（直接输出16步） =====================

class LSTMMultiStepDirect(nn.Module):
    """LSTM直接预测16步，无误差累积"""

    def __init__(self, input_dim, hidden_dim=256, pred_len=16):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, dropout=0.2, num_layers=2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, pred_len)
        )

    def forward(self, x):
        lstm_out, (h_n, _) = self.lstm(x)
        # 使用最后一步的隐藏状态
        last_hidden = h_n[-1, :, :]  # (batch, hidden_dim)
        return self.fc(last_hidden)  # (batch, pred_len)


class TransformerMultiStepDirect(nn.Module):
    """Transformer直接预测16步，无误差累积"""

    def __init__(self, input_dim, d_model=128, nhead=8, feed_dim=256, pred_len=16):
        super().__init__()
        self.emb = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=feed_dim,
            batch_first=True,
            dropout=0.1
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

        self.fc = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, pred_len)
        )

    def forward(self, x):
        x = self.emb(x)
        x = self.pos(x)
        enc_out = self.encoder(x)
        # 使用全局平均池化，利用所有时间步的信息
        pooled = enc_out.mean(dim=1)  # (batch, d_model)
        return self.fc(pooled)  # (batch, pred_len)


# ===================== 5. 训练/验证函数 =====================
def train_one_epoch(model, loader, loss_fn, opt):
    model.train()
    total_loss = 0.0
    for bx, by in loader:
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        opt.zero_grad()
        pred = model(bx)
        loss = loss_fn(pred, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
        opt.step()
        total_loss += loss.item() * bx.shape[0]
    return total_loss / len(loader.dataset)


def val_one_epoch(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            pred = model(bx)
            loss = loss_fn(pred, by)
            total_loss += loss.item() * bx.shape[0]
    return total_loss / len(loader.dataset)


# ===================== 6. 指标与绘图 =====================
def get_metrics(y_true_raw, y_pred_raw):
    mae = mean_absolute_error(y_true_raw, y_pred_raw)
    mse = mean_squared_error(y_true_raw, y_pred_raw)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true_raw, y_pred_raw)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def plot_compare(task_name, y_true_raw, y_lr_raw, y_lstm_raw, y_trans_raw):
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    show_num = min(300, len(y_true_raw))
    plt.figure(figsize=(15, 6))
    plt.plot(y_true_raw[:show_num].flatten(), label="真实风速(原始尺度)", c="black", lw=1.2)
    plt.plot(y_lr_raw[:show_num].flatten(), label="LinearRegression", c="#ff3333", alpha=0.7)
    plt.plot(y_lstm_raw[:show_num].flatten(), label="LSTM-Direct(改进)", c="#2266dd", alpha=0.8)
    plt.plot(y_trans_raw[:show_num].flatten(), label="Transformer-Direct(改进)", c="#22aa33", alpha=0.8)
    plt.title(f"{task_name} 测试集预测对比图（原始风速 m/s）")
    plt.xlabel("样本序号")
    plt.ylabel("100m平均风速 (m/s)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"{task_name}_pred_compare_improved.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"已保存图片: {task_name}_pred_compare_improved.png")


# ===================== 主程序：只运行 task_B =====================
if __name__ == "__main__":
    print("=" * 60)
    print("开始执行 task_B_8h_16h 多步预测（改进版）")
    print("历史窗口: 8h, 预测步数: 16h")
    print("=" * 60)

    # 1. 加载数据
    X_train_raw, y_train_raw, X_val_raw, y_val_raw, X_test_raw, y_test_raw, feat_d, t_mean, t_std = load_split_data()
    print(f"特征维度: {feat_d}")
    print(f"训练集大小: {len(X_train_raw)}")
    print(f"验证集大小: {len(X_val_raw)}")
    print(f"测试集大小: {len(X_test_raw)}")

    # 2. 构造时序样本
    task_name = "task_B_8h_16h"
    his_len = HIS_LEN
    pred_len = PRED_LEN

    print(f"\n构造时序样本 (历史{HIS_LEN}h → 预测{PRED_LEN}h)...")
    x_train_seq, y_train_seq = create_seq(X_train_raw, y_train_raw, his_len, pred_len)
    x_val_seq, y_val_seq = create_seq(X_val_raw, y_val_raw, his_len, pred_len)
    x_test_seq, y_test_seq = create_seq(X_test_raw, y_test_raw, his_len, pred_len)

    print(f"训练样本数: {len(x_train_seq)}")
    print(f"验证样本数: {len(x_val_seq)}")
    print(f"测试样本数: {len(x_test_seq)}")

    # 3. 创建DataLoader
    train_ds = WindSeqDataset(x_train_seq, y_train_seq)
    val_ds = WindSeqDataset(x_val_seq, y_val_seq)
    test_ds = WindSeqDataset(x_test_seq, y_test_seq)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    test_gt_norm = y_test_seq.copy()
    task_metric = {}
    loss_func = nn.MSELoss()

    # ===================== 模型1：线性回归 =====================
    print("\n" + "=" * 50)
    print("训练 LinearRegression（基线）...")
    print("=" * 50)

    x_train_flat = x_train_seq.reshape(x_train_seq.shape[0], -1)
    x_test_flat = x_test_seq.reshape(x_test_seq.shape[0], -1)

    lr = LinearRegression()
    lr.fit(x_train_flat, y_train_seq)
    y_pred_lr_norm = lr.predict(x_test_flat)

    y_gt_raw = inverse_target(test_gt_norm, t_mean, t_std)
    y_lr_raw = inverse_target(y_pred_lr_norm, t_mean, t_std)
    task_metric["LinearRegression"] = get_metrics(y_gt_raw, y_lr_raw)
    print(f"线性回归指标:")
    print(f"  MAE:  {task_metric['LinearRegression']['MAE']:.4f} m/s")
    print(f"  RMSE: {task_metric['LinearRegression']['RMSE']:.4f} m/s")
    print(f"  R²:   {task_metric['LinearRegression']['R2']:.4f}")

    # ===================== 模型2：LSTM 直接预测 =====================
    print("\n" + "=" * 50)
    print("训练 LSTM-Direct（改进版）...")
    print("=" * 50)

    lstm_net = LSTMMultiStepDirect(input_dim=feat_d, hidden_dim=256, pred_len=pred_len).to(DEVICE)
    opt_lstm = optim.Adam(lstm_net.parameters(), lr=LR, weight_decay=1e-5)
    best_val_loss = float("inf")
    lstm_save = "task_B_lstm_direct_best.pth"

    for ep in range(EPOCHS):
        tr_loss = train_one_epoch(lstm_net, train_loader, loss_func, opt_lstm)
        va_loss = val_one_epoch(lstm_net, val_loader, loss_func)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(lstm_net.state_dict(), lstm_save)

        if (ep + 1) % 10 == 0:
            print(f"Epoch {ep + 1:2d}/{EPOCHS} | Train Loss: {tr_loss:.6f} | Val Loss: {va_loss:.6f}")

    # 加载最优模型并推理
    lstm_net.load_state_dict(torch.load(lstm_save, map_location=DEVICE))
    lstm_net.eval()
    y_pred_lstm_norm = []
    with torch.no_grad():
        for bx, _ in test_loader:
            bx = bx.to(DEVICE)
            y_pred_lstm_norm.append(lstm_net(bx).cpu().numpy())
    y_pred_lstm_norm = np.concatenate(y_pred_lstm_norm, axis=0)
    y_lstm_raw = inverse_target(y_pred_lstm_norm, t_mean, t_std)
    task_metric["LSTM-Direct"] = get_metrics(y_gt_raw, y_lstm_raw)
    print(f"\nLSTM-Direct 指标:")
    print(f"  MAE:  {task_metric['LSTM-Direct']['MAE']:.4f} m/s")
    print(f"  RMSE: {task_metric['LSTM-Direct']['RMSE']:.4f} m/s")
    print(f"  R²:   {task_metric['LSTM-Direct']['R2']:.4f}")

    # ===================== 模型3：Transformer 直接预测 =====================
    print("\n" + "=" * 50)
    print("训练 Transformer-Direct（改进版）...")
    print("=" * 50)

    trans_net = TransformerMultiStepDirect(
        input_dim=feat_d,
        d_model=128,
        nhead=8,
        feed_dim=256,
        pred_len=pred_len
    ).to(DEVICE)
    opt_trans = optim.Adam(trans_net.parameters(), lr=LR, weight_decay=1e-5)
    best_val_loss = float("inf")
    trans_save = "task_B_transformer_direct_best.pth"

    for ep in range(EPOCHS):
        tr_loss = train_one_epoch(trans_net, train_loader, loss_func, opt_trans)
        va_loss = val_one_epoch(trans_net, val_loader, loss_func)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(trans_net.state_dict(), trans_save)

        if (ep + 1) % 10 == 0:
            print(f"Epoch {ep + 1:2d}/{EPOCHS} | Train Loss: {tr_loss:.6f} | Val Loss: {va_loss:.6f}")

    # 加载最优模型并推理
    trans_net.load_state_dict(torch.load(trans_save, map_location=DEVICE))
    trans_net.eval()
    y_pred_trans_norm = []
    with torch.no_grad():
        for bx, _ in test_loader:
            bx = bx.to(DEVICE)
            y_pred_trans_norm.append(trans_net(bx).cpu().numpy())
    y_pred_trans_norm = np.concatenate(y_pred_trans_norm, axis=0)
    y_trans_raw = inverse_target(y_pred_trans_norm, t_mean, t_std)
    task_metric["Transformer-Direct"] = get_metrics(y_gt_raw, y_trans_raw)
    print(f"\nTransformer-Direct 指标:")
    print(f"  MAE:  {task_metric['Transformer-Direct']['MAE']:.4f} m/s")
    print(f"  RMSE: {task_metric['Transformer-Direct']['RMSE']:.4f} m/s")
    print(f"  R²:   {task_metric['Transformer-Direct']['R2']:.4f}")

    # ===================== 绘制对比图 =====================
    print("\n绘制预测对比图...")
    plot_compare(task_name, y_gt_raw, y_lr_raw, y_lstm_raw, y_trans_raw)

    # ===================== 保存结果 =====================
    result_all = []
    for m_name, met in task_metric.items():
        row = {
            "任务名称": task_name,
            "历史窗口": his_len,
            "预测步数": pred_len,
            "模型": m_name,
            "MAE(m/s)": met["MAE"],
            "MSE(m²/s²)": met["MSE"],
            "RMSE(m/s)": met["RMSE"],
            "R2": met["R2"]
        }
        result_all.append(row)

    res_df = pd.DataFrame(result_all)
    res_df.to_csv("task_B_improved_results.csv", index=False, encoding="utf-8-sig")

    # ===================== 输出汇总 =====================
    print("\n" + "=" * 60)
    print("task_B_8h_16h 改进版实验结果汇总")
    print("=" * 60)
    print(res_df.to_string(index=False))
    print("\n结果已保存至: task_B_improved_results.csv")
    print("对比图已保存至: task_B_8h_16h_pred_compare_improved.png")
    print("\n全部完成！")