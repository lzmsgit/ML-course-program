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
SINGLE_HIS_WIN = 24
MULTI_HIS_WIN = 8
TASK_LIST = [
    ("single_step", SINGLE_HIS_WIN, 1),
    ("task_A_8h_1h", MULTI_HIS_WIN, 1),
    ("task_B_8h_16h", MULTI_HIS_WIN, 16)
]
BATCH_SIZE = 64
EPOCHS = 30
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_PATH = "train_data.parquet"
VAL_PATH = "val_data.parquet"
TEST_PATH = "test_data.parquet"
SCALER_PATH = "std_scaler.joblib"
TIME_COL = "Timestamp"
TARGET = "SpeedAvg_100m"

# ===================== 1. 加载数据 & 分离特征/目标，单独处理目标缩放 =====================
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

    # 正确获取目标变量缩放参数：单独拟合目标列，不从特征索引查找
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
        self.y = torch.from_numpy(y_arr).float() # shape [N, pred_len]
    def __len__(self):
        return len(self.x)
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# ===================== 3. 位置编码 & 因果掩码 =====================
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

def generate_causal_mask(seq_len):
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
    mask = mask.masked_fill(mask == 1, float("-inf"))
    return mask

# ===================== 4. Seq2Seq LSTM =====================
class LSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
    def forward(self, x):
        _, (h, c) = self.lstm(x)
        return h, c

class LSTMDecoder(nn.Module):
    def __init__(self, hidden_dim=128, out_dim=1):
        super().__init__()
        self.lstm = nn.LSTM(out_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, out_dim)
    def forward(self, step_in, h, c):
        out, (h_new, c_new) = self.lstm(step_in, (h, c))
        pred = self.fc(out)
        return pred, h_new, c_new

class Seq2SeqLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, pred_len=1):
        super().__init__()
        self.encoder = LSTMEncoder(input_dim, hidden_dim)
        self.decoder = LSTMDecoder(hidden_dim)
        self.pred_len = pred_len
    def forward(self, src, tgt_teacher=None):
        batch = src.shape[0]
        h, c = self.encoder(src)
        dec_in = torch.zeros(batch, 1, 1).to(src.device)
        outputs = []
        for i in range(self.pred_len):
            pred_step, h, c = self.decoder(dec_in, h, c)
            outputs.append(pred_step)
            # Teacher Forcing
            if tgt_teacher is not None:
                dec_in = tgt_teacher[:, i:i+1].unsqueeze(-1)
            else:
                dec_in = pred_step
        out_3d = torch.cat(outputs, dim=1) # [B, pred_len, 1]
        return out_3d.squeeze(-1) # 压缩通道维 [B, pred_len]

# ===================== 5. 修复Transformer解码器逻辑 =====================
class TransformerSeq2Seq(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, feed_dim=128, pred_len=1):
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        self.emb_src = nn.Linear(input_dim, d_model)
        self.emb_tgt = nn.Linear(1, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, feed_dim, batch_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, feed_dim, batch_first=True, dropout=0.1)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, src, tgt_teacher=None):
        batch = src.shape[0]
        src_emb = self.pos(self.emb_src(src))
        memory = self.encoder(src_emb)
        outputs = []
        dec_in = torch.zeros(batch, 1, 1).to(src.device)

        for i in range(self.pred_len):
            tgt_emb = self.pos(self.emb_tgt(dec_in))
            mask = generate_causal_mask(dec_in.size(1)).to(src.device)
            dec_out = self.decoder(tgt_emb, memory, tgt_mask=mask)
            pred_step = self.fc_out(dec_out[:, -1:, :])
            outputs.append(pred_step)
            # Teacher Forcing训练；推理只用自身预测值
            if tgt_teacher is not None:
                dec_in = tgt_teacher[:, :i+1].unsqueeze(-1)
            else:
                dec_in = torch.cat([dec_in, pred_step], dim=1)
        out_3d = torch.cat(outputs, dim=1)
        return out_3d.squeeze(-1) # [B, pred_len] 匹配标签维度

# ===================== 6. 训练/验证函数 =====================
def train_one_epoch(model, loader, loss_fn, opt):
    model.train()
    total_loss = 0.0
    for bx, by in loader:
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        opt.zero_grad()
        # 训练启用teacher forcing
        pred = model(bx, tgt_teacher=by)
        loss = loss_fn(pred, by)
        loss.backward()
        opt.step()
        total_loss += loss.item() * bx.shape[0]
    return total_loss / len(loader.dataset)

def val_one_epoch(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            # 验证推理无teacher forcing，纯自回归
            pred = model(bx)
            loss = loss_fn(pred, by)
            total_loss += loss.item() * bx.shape[0]
    return total_loss / len(loader.dataset)

# ===================== 7. 指标与绘图 =====================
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
    plt.plot(y_lstm_raw[:show_num].flatten(), label="Seq2Seq-LSTM", c="#2266dd", alpha=0.8)
    plt.plot(y_trans_raw[:show_num].flatten(), label="Seq2Seq-Transformer", c="#22aa33", alpha=0.8)
    plt.title(f"{task_name} 测试集预测对比图（原始风速 m/s）")
    plt.xlabel("样本序号")
    plt.ylabel("100m平均风速 (m/s)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"{task_name}_pred_compare.png", dpi=300, bbox_inches="tight")
    plt.close()

# ===================== 主程序 =====================
if __name__ == "__main__":
    X_train_raw, y_train_raw, X_val_raw, y_val_raw, X_test_raw, y_test_raw, feat_d, t_mean, t_std = load_split_data()
    loss_func = nn.MSELoss()
    result_all = []

    for task_name, his_len, pred_len in TASK_LIST:
        print(f"\n===== {task_name} 历史窗口{his_len}，预测{pred_len}步 =====")
        x_train_seq, y_train_seq = create_seq(X_train_raw, y_train_raw, his_len, pred_len)
        x_val_seq, y_val_seq = create_seq(X_val_raw, y_val_raw, his_len, pred_len)
        x_test_seq, y_test_seq = create_seq(X_test_raw, y_test_raw, his_len, pred_len)

        train_ds = WindSeqDataset(x_train_seq, y_train_seq)
        val_ds = WindSeqDataset(x_val_seq, y_val_seq)
        test_ds = WindSeqDataset(x_test_seq, y_test_seq)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

        test_gt_norm = y_test_seq.copy()
        task_metric = {}

        # 1. 线性回归
        print("训练 LinearRegression...")
        x_train_flat = x_train_seq.reshape(x_train_seq.shape[0], -1)
        x_test_flat = x_test_seq.reshape(x_test_seq.shape[0], -1)
        lr = LinearRegression()
        lr.fit(x_train_flat, y_train_seq)
        y_pred_lr_norm = lr.predict(x_test_flat)
        y_gt_raw = inverse_target(test_gt_norm, t_mean, t_std)
        y_lr_raw = inverse_target(y_pred_lr_norm, t_mean, t_std)
        task_metric["LinearRegression"] = get_metrics(y_gt_raw, y_lr_raw)
        print(f"线性回归指标：{task_metric['LinearRegression']}")

        # 2. Seq2Seq LSTM
        print("训练 Seq2Seq LSTM...")
        lstm_net = Seq2SeqLSTM(input_dim=feat_d, pred_len=pred_len).to(DEVICE)
        opt_lstm = optim.Adam(lstm_net.parameters(), lr=LR)
        best_val_loss = float("inf")
        lstm_save = f"{task_name}_lstm_best.pth"
        for ep in range(EPOCHS):
            tr_loss = train_one_epoch(lstm_net, train_loader, loss_func, opt_lstm)
            va_loss = val_one_epoch(lstm_net, val_loader, loss_func)
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                torch.save(lstm_net.state_dict(), lstm_save)
        lstm_net.load_state_dict(torch.load(lstm_save, map_location=DEVICE))
        lstm_net.eval()
        y_pred_lstm_norm = []
        with torch.no_grad():
            for bx, _ in test_loader:
                bx = bx.to(DEVICE)
                y_pred_lstm_norm.append(lstm_net(bx).cpu().numpy())
        y_pred_lstm_norm = np.concatenate(y_pred_lstm_norm, axis=0)
        y_lstm_raw = inverse_target(y_pred_lstm_norm, t_mean, t_std)
        task_metric["Seq2Seq-LSTM"] = get_metrics(y_gt_raw, y_lstm_raw)
        print(f"LSTM指标：{task_metric['Seq2Seq-LSTM']}")

        # 3. Transformer Seq2Seq
        print("训练 Seq2Seq Transformer...")
        trans_net = TransformerSeq2Seq(input_dim=feat_d, pred_len=pred_len).to(DEVICE)
        opt_trans = optim.Adam(trans_net.parameters(), lr=LR)
        best_val_loss = float("inf")
        trans_save = f"{task_name}_transformer_best.pth"
        for ep in range(EPOCHS):
            tr_loss = train_one_epoch(trans_net, train_loader, loss_func, opt_trans)
            va_loss = val_one_epoch(trans_net, val_loader, loss_func)
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                torch.save(trans_net.state_dict(), trans_save)
        trans_net.load_state_dict(torch.load(trans_save, map_location=DEVICE))
        trans_net.eval()
        y_pred_trans_norm = []
        with torch.no_grad():
            for bx, _ in test_loader:
                bx = bx.to(DEVICE)
                y_pred_trans_norm.append(trans_net(bx).cpu().numpy())
        y_pred_trans_norm = np.concatenate(y_pred_trans_norm, axis=0)
        y_trans_raw = inverse_target(y_pred_trans_norm, t_mean, t_std)
        task_metric["Seq2Seq-Transformer"] = get_metrics(y_gt_raw, y_trans_raw)
        print(f"Transformer指标：{task_metric['Seq2Seq-Transformer']}")

        plot_compare(task_name, y_gt_raw, y_lr_raw, y_lstm_raw, y_trans_raw)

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
    res_df.to_csv("model_metrics_summary_raw_scale.csv", index=False, encoding="utf-8-sig")
    print("\n全部实验完成，指标文件已输出")
    print(res_df)