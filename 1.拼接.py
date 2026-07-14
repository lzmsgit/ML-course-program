import os
import pandas as pd

def load_one_height(folder):
    file_names = os.listdir(folder)
    df_list = []
    for fname in file_names:
        if fname.endswith(".parquet"):
            file_path = os.path.join(folder, fname)
            df = pd.read_parquet(file_path)
            df_list.append(df)
    df_total = pd.concat(df_list, axis=0, ignore_index=True)

    # 时间列重命名用于合并
    df_total.rename(columns={"Date & Time Stamp": "Timestamp"}, inplace=True)
    height_tag = folder.split("_")[-1]
    # 字段增加高度后缀区分
    rename_map = {
        "SpeedAvg": f"SpeedAvg_{height_tag}",
        "SpeedMax": f"SpeedMax_{height_tag}",
        "DirectionAvg": f"DirectionAvg_{height_tag}",
        "TemperatureAvg": f"TemperatureAvg_{height_tag}",
        "TemperatureMax": f"TemperatureMax_{height_tag}",
        "PressureAvg": f"PressureAvg_{height_tag}",
        "PressureMax": f"PressureMax_{height_tag}",
        "HumidityAvg": f"HumidityAvg_{height_tag}",
        "HumidityMax": f"HumidityMax_{height_tag}"
    }
    df_total = df_total.rename(columns=rename_map)
    # 仅删除冗余height列
    if "height" in df_total.columns:
        df_total.drop(columns="height", inplace=True)
    print(f"【{folder}】加载完成")
    return df_total

def merge_all_by_time():
    df10 = load_one_height("raw_data_10m")
    df50 = load_one_height("raw_data_50m")
    df100 = load_one_height("raw_data_100m")

    # outer合并，保留全部时间，缺失自动生成NaN，不删除任何样本
    merge_df = pd.merge(df10, df50, on="Timestamp", how="outer")
    merge_df = pd.merge(merge_df, df100, on="Timestamp", how="outer")

    merge_df["Timestamp"] = pd.to_datetime(merge_df["Timestamp"])
    merge_df = merge_df.sort_values("Timestamp", ignore_index=True)

    print("\n==== 全部数据拼接完成 ====")
    print(f"总样本行数：{merge_df.shape[0]}")
    print(f"总特征列数：{merge_df.shape[1]}")
    print("前5行：")
    print(merge_df.head())
    return merge_df

if __name__ == "__main__":
    data = merge_all_by_time()
    # 输出完整含缺失的合并数据集
    data.to_parquet("merged_wind_data.parquet", index=False)