import pandas as pd
import requests
from datetime import datetime
import os

# ================= 1. 配置区域 (请根据需求修改) =================
# 陆丰电站坐标
LATITUDE = 22.95
LONGITUDE = 115.65

# 导出数据的时间范围
# 注意：API最多支持一次请求约 1.5 年的数据，建议分批导出更长范围
START_DATE = datetime(2024, 12, 1)  # 修改为你的起始日期
END_DATE = datetime(2025, 10, 30)   # 修改为你的结束日期

# 导出文件名
CSV_FILENAME = "ERA5_Lufeng_Daily_Features_Export.csv"

# ================= 2. 数据获取与聚合函数 =================
def fetch_and_aggregate_weather(lat, lon, start_date, end_date):
    """
    从 Open-Meteo (ERA5) API 获取小时级气象数据，并聚合为日级特征。
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    
    # 请求所有对光伏建模有用的参数
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime('%Y-%m-%d'),
        "end_date": end_date.strftime('%Y-%m-%d'),
        "hourly": "shortwave_radiation,direct_radiation,diffuse_radiation,temperature_2m,rain,cloud_cover,relative_humidity_2m",
        "timezone": "Asia/Shanghai" 
    }
    
    print(f"\n>>> 正在请求 Open-Meteo (ERA5) 气象数据...")
    print(f"    范围: {start_date.date()} 至 {end_date.date()}")
    
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status() # 检查 HTTP 状态码，如果失败则抛出异常
        data = r.json()
    except requests.exceptions.RequestException as e:
        print(f"!!! API 请求失败: {e}")
        return None

    # 将 JSON 数据转换为 DataFrame
    hourly_data = data['hourly']
    df = pd.DataFrame(hourly_data)
    df['time'] = pd.to_datetime(df['time'])
    df = df.set_index('time')

    # 重命名列以匹配你之前模型中的特征名
    df = df.rename(columns={
        'shortwave_radiation': 'GHI',
        'direct_radiation': 'DNI',
        'diffuse_radiation': 'DHI',
        'temperature_2m': 'Temp',
        'rain': 'Rain',
        'cloud_cover': 'CloudCover',
        'relative_humidity_2m': 'Humidity'
    })
    
    # === 日级聚合逻辑：与你的模型训练保持一致 ===
    daily_df = df.resample('D').agg({
        'GHI': 'sum',           # 辐射量累加
        'DNI': 'sum',
        'DHI': 'sum',
        'Temp': 'mean',         # 温度、湿度、云量取平均
        'Rain': 'sum',          # 降雨量累加
        'CloudCover': 'mean',
        'Humidity': 'mean'
    }).dropna()
    
    return daily_df

# ================= 3. 主程序执行与导出 =================
def main():
    # 1. 获取数据
    df_weather = fetch_and_aggregate_weather(LATITUDE, LONGITUDE, START_DATE, END_DATE)
    
    if df_weather is not None and not df_weather.empty:
        # 2. 添加时间特征 (与模型训练的特征保持一致)
        df_weather['Month'] = df_weather.index.month
        df_weather['DayOfYear'] = df_weather.index.dayofyear
        
        # 3. 导出到 CSV 文件
        try:
            # index=True 将日期索引作为 CSV 的第一列
            df_weather.to_csv(CSV_FILENAME, encoding='utf-8', index=True)
            print("-" * 50)
            print(f" [成功] 数据导出完成！共 {len(df_weather)} 天记录。")
            print(f" 文件已保存为: {CSV_FILENAME}")
            print(" 请在当前运行目录下查找此文件。")
            print("-" * 50)
        except Exception as e:
            print(f" [警告] 无法保存文件 '{CSV_FILENAME}'，请检查权限: {e}")
    else:
        print("数据获取失败或数据为空，未生成 CSV 文件。")

if __name__ == "__main__":
    main()