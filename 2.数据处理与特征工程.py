import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import dump

# ====================== 1. 读取合并数据集 ======================
df = pd.read_parquet("merged_wind_data.parquet")
print("原始数据集形状：", df.shape)
print("\n原始各列缺失值统计：")
print(df.isnull().sum())

time_col = "Timestamp"
target = "SpeedAvg_100m"
feature_cols = [col for col in df.columns if col not in [time_col, target]]

df[time_col] = pd.to_datetime(df[time_col])
df = df.set_index(time_col)

# ====================== 2. 全局基础清洗（划分前原始缺失/异常处理） ======================
df[feature_cols] = df[feature_cols].interpolate(method="time")
df = df.reset_index()

for col in feature_cols:
    suffix = col.split("_")[-1]
    same_height = [c for c in feature_cols if c.endswith(f"_{suffix}")]
    fill_val = df[same_height].mean().mean()
    df[col] = df[col].fillna(fill_val)

def clip_outlier(series):
    mu = series.mean()
    sigma = series.std()
    return series.clip(mu - 3 * sigma, mu + 3 * sigma)

for col in feature_cols:
    df[col] = clip_outlier(df[col])

print("\n全局清洗后缺失总数：", df.isnull().sum().sum())

# ====================== 3. 严格时序划分7:2:1（先切分，后构造分段特征） ======================
window_size = 3
total_len = len(df)
train_split = int(total_len * 0.7)
val_split = int(total_len * 0.9)

train_df = df.iloc[:train_split].copy()
val_df = df.iloc[train_split:val_split].copy()
test_df = df.iloc[val_split:].copy()

# ====================== 4. 分段构造滑动窗口特征（shift(1)消除同期数据泄露） ======================
def add_window_feats(data):
    data = data.copy()
    data["SpeedAvg_10m_mean3"] = data["SpeedAvg_10m"].shift(1).rolling(window_size).mean()
    data["SpeedAvg_10m_std3"] = data["SpeedAvg_10m"].shift(1).rolling(window_size).std()
    data["SpeedAvg_50m_mean3"] = data["SpeedAvg_50m"].shift(1).rolling(window_size).mean()
    data["SpeedAvg_100m_mean3"] = data["SpeedAvg_100m"].shift(1).rolling(window_size).mean()
    data = data.fillna(data.mean(numeric_only=True))
    return data

train_df = add_window_feats(train_df)
val_df = add_window_feats(val_df)
test_df = add_window_feats(test_df)

# ====================== 5. 时间衍生特征 + 垂直风切变差值特征 ======================
def add_time_diff_feats(data):
    data = data.copy()
    data["hour"] = data["Timestamp"].dt.hour
    data["dayofweek"] = data["Timestamp"].dt.dayofweek
    data["month"] = data["Timestamp"].dt.month
    data["speed_10_50_diff"] = data["SpeedAvg_50m"] - data["SpeedAvg_10m"]
    data["speed_50_100_diff"] = data["SpeedAvg_100m"] - data["SpeedAvg_50m"]
    return data

train_df = add_time_diff_feats(train_df)
val_df = add_time_diff_feats(val_df)
test_df = add_time_diff_feats(test_df)

# ====================== 6. 特征标准化（仅自变量，目标变量完全不缩放） ======================
def get_feat_list(data):
    return [c for c in data.columns if c not in [time_col, target]]

train_feats = get_feat_list(train_df)
scaler = StandardScaler()
train_df[train_feats] = scaler.fit_transform(train_df[train_feats])
val_df[train_feats] = scaler.transform(val_df[train_feats])
test_df[train_feats] = scaler.transform(test_df[train_feats])


dump(scaler, "std_scaler.joblib")


train_df.to_parquet("train_data.parquet", index=False)
val_df.to_parquet("val_data.parquet", index=False)
test_df.to_parquet("test_data.parquet", index=False)
df.to_parquet("cleaned_all_data.parquet", index=False)


print(f"\n训练集样本数量：{train_df.shape[0]} 行")
print(f"验证集样本数量：{val_df.shape[0]} 行")
print(f"测试集样本数量：{test_df.shape[0]} 行")
print("数据处理流程全部执行完毕，数据集与缩放器文件已保存！")