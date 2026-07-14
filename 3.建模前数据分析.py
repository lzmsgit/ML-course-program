import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams['font.size'] = 9

# 创建图片保存文件夹
save_dir = "eda_plots"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 读取清洗数据集
df = pd.read_parquet("cleaned_all_data.parquet")
print("数据集总样本量：", df.shape[0])
print("全部字段列表：")
print(df.columns.tolist())
target_col = "SpeedAvg_100m"

# -------------------------- 图1：目标变量100m风速分布直方图 --------------------------
plt.figure(figsize=(8, 4))
sns.histplot(data=df, x=target_col, bins=40, color="#2E86AB")
plt.title("100m平均风速分布直方图")
plt.xlabel("平均风速 m/s")
plt.ylabel("样本数量")
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "01_target_speed_dist.png"))
plt.close()
print("已生成：01_target_speed_dist.png")

# -------------------------- 图2：100m风速全局时序趋势 --------------------------
plt.figure(figsize=(12, 4))
time_axis = pd.to_datetime(df["Timestamp"])
plt.plot(time_axis, df[target_col], linewidth=0.6, color="#A23B72")
plt.title("100m平均风速全量时序变化曲线")
plt.xlabel("时间")
plt.ylabel("风速 m/s")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "02_target_time_series.png"))
plt.close()
print("已生成：02_target_time_series.png")

# -------------------------- 图3：特征相关性热力图 --------------------------
num_cols = df.select_dtypes(include=["float64", "int64"]).columns
corr_mat = df[num_cols].corr()
plt.figure(figsize=(14, 12))
sns.heatmap(corr_mat, cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True, cbar_kws={"shrink":0.7})
plt.title("全量数值特征相关性热力图", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "03_correlation_heatmap.png"))
plt.close()
print("已生成：03_correlation_heatmap.png")

# -------------------------- 图4：日内小时周期（有hour列才绘制） --------------------------
if "hour" in df.columns:
    hour_mean = df.groupby("hour")[target_col].mean()
    plt.figure(figsize=(8, 4))
    plt.plot(hour_mean.index, hour_mean.values, marker="o", color="#F18F01")
    plt.title("日内24小时平均风速变化周期")
    plt.xlabel("小时")
    plt.ylabel("平均风速 m/s")
    plt.xticks(range(0, 24))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "04_hour_cycle.png"))
    plt.close()
    print("已生成：04_hour_cycle.png")
else:
    print("警告：数据集无hour字段，跳过小时周期图")

# -------------------------- 图5：月度周期（有month列才绘制） --------------------------
if "month" in df.columns:
    month_mean = df.groupby("month")[target_col].mean()
    plt.figure(figsize=(8, 4))
    plt.plot(month_mean.index, month_mean.values, marker="s", color="#C73E1D")
    plt.title("月度平均风速变化周期")
    plt.xlabel("月份")
    plt.ylabel("平均风速 m/s")
    plt.xticks(range(1, 13))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "05_month_cycle.png"))
    plt.close()
    print("已生成：05_month_cycle.png")
else:
    print("警告：数据集无month字段，跳过月度周期图")

# -------------------------- 图6：三层高度风速对比 --------------------------
plt.figure(figsize=(12, 4))
plt.plot(time_axis, df["SpeedAvg_10m"], label="10m风速", linewidth=0.7)
plt.plot(time_axis, df["SpeedAvg_50m"], label="50m风速", linewidth=0.7)
plt.plot(time_axis, df["SpeedAvg_100m"], label="100m风速", linewidth=0.7)
plt.title("10m/50m/100m三层高度平均风速时序对比")
plt.xlabel("时间")
plt.ylabel("风速 m/s")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "06_multi_height_wind.png"))
plt.close()
print("已生成：06_multi_height_wind.png")

# -------------------------- 图7：风切变差值分布（存在差值列才绘制） --------------------------
diff1 = "speed_10_50_diff"
diff2 = "speed_50_100_diff"
if diff1 in df.columns and diff2 in df.columns:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df[diff1], ax=ax1, bins=30, color="#6A994E")
    ax1.set_title("10m-50m风速差值分布")
    ax1.set_xlabel("风速差 m/s")

    sns.histplot(df[diff2], ax=ax2, bins=30, color="#577590")
    ax2.set_title("50m-100m风速差值分布")
    ax2.set_xlabel("风速差 m/s")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "07_wind_shear_dist.png"))
    plt.close()
    print("已生成：07_wind_shear_dist.png")
else:
    print(f"警告：缺失{diff1}或{diff2}字段，跳过风切变分布图")

print(f"\n===== EDA绘图全部执行完毕 =====")
print(f"所有图片保存在文件夹：{save_dir}")