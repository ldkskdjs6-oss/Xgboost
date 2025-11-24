import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os

# 陆丰明阳电站坐标
LATITUDE = 22.95
LONGITUDE = 115.65
FILE_PATH = "陆丰明阳光伏发电站数据3.csv"

def set_cloud_font():
    plt.rcParams['axes.unicode_minus'] = False
    font_list = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Heiti TC', 'Arial Unicode MS']
    import matplotlib.font_manager
    system_fonts = set([f.name for f in matplotlib.font_manager.fontManager.ttflist])
    for font in font_list:
        if font in system_fonts:
            plt.rcParams['font.sans-serif'] = [font]
            return font
    return None

has_chinese_font = set_cloud_font()
#获取数据
def get_open_meteo_data(lat, lon, start_date, end_date):
    """
    获取 ERA5 (Open-Meteo) 数据，包含：辐射、温度、降雨、云量、湿度
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
 
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime('%Y-%m-%d'),
        "end_date": end_date.strftime('%Y-%m-%d'),
        "hourly": "shortwave_radiation,direct_radiation,diffuse_radiation,temperature_2m,rain,cloud_cover,relative_humidity_2m",
        "timezone": "Asia/Shanghai" 
    }
    
    print(f"正在请求 Open-Meteo 气象数据 ({start_date.date()} - {end_date.date()})...")
    try:
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"API 请求失败: {e}")
        return None

    hourly_data = data['hourly']
    df = pd.DataFrame(hourly_data)
    df['time'] = pd.to_datetime(df['time'])
    df = df.set_index('time')

    df = df.rename(columns={
        'shortwave_radiation': 'GHI',          
        'direct_radiation': 'DNI',            
        'diffuse_radiation': 'DHI',           
        'temperature_2m': 'Temp',           
        'rain': 'Rain',                         
        'cloud_cover': 'CloudCover',            
        'relative_humidity_2m': 'Humidity'      
    })
    

    daily_df = df.resample('D').agg({
        'GHI': 'sum',
        'DNI': 'sum',
        'DHI': 'sum',
        'Temp': 'mean',
        'Rain': 'sum',
        'CloudCover': 'mean',
        'Humidity': 'mean'
    })
    
    return daily_df

print(">>> 步骤1：读取实测数据...")
if not os.path.exists(FILE_PATH):
    print(f"错误：找不到文件 '{FILE_PATH}'")
    exit()

df_meas = pd.read_csv(FILE_PATH, header=None, encoding='utf-8', dtype=str)
df_meas.columns = ['date_str', 'energy_str']

def clean_energy(x):
    if pd.isna(x): return np.nan
    s = str(x).replace(' ', '').replace(',', '').strip()
    try: return float(s)
    except: return np.nan

def parse_date(s):
    try:
        s = str(s).strip().replace('年', '-').replace('月', '-').replace('日', '')
        return pd.to_datetime(s).normalize() # normalize 确保时间为 00:00:00
    except: return pd.NaT

df_meas['Measured_Energy'] = df_meas['energy_str'].apply(clean_energy)
df_meas['Date'] = df_meas['date_str'].apply(parse_date)
df_meas = df_meas.dropna(subset=['Date', 'Measured_Energy']).set_index('Date').sort_index()

# 去除 <= 0 的异常值
df_meas = df_meas[df_meas['Measured_Energy'] > 0]

start_date = df_meas.index.min()
end_date = df_meas.index.max()
print(f"实测数据范围：{start_date.date()} 至 {end_date.date()}，共 {len(df_meas)} 天")

# 获取气象数据并融合 
print("\n>>> 步骤2：获取气象特征...")
weather_data = get_open_meteo_data(LATITUDE, LONGITUDE, start_date, end_date)

if weather_data is None:
    exit()

dataset = pd.concat([weather_data, df_meas[['Measured_Energy']]], axis=1).dropna()

# 添加时间特征
dataset['Month'] = dataset.index.month
dataset['DayOfYear'] = dataset.index.dayofyear

print(f"最终建模数据集样本数: {len(dataset)}")

#数据清洗 (剔除停机/故障数据)
print("\n>>> 步骤2.5：正在执行异常数据清洗...")

# 1. 计算历史发电量的最大值，作为参考基准
max_energy_hist = dataset['Measured_Energy'].max()

# 2. 定义异常判定规则：
# 规则A：辐射量较多 (日累计辐射 GHI > 1500 Wh/m2) —— 天气较为晴朗
# 规则B：发电量极低 (低于历史峰值的 5%) —— 说明几乎没发电
# 同时满足 A 和 B，说明是“有太阳但没发电”，即故障或限电
mask_outage = (dataset['GHI'] > 1500) & (dataset['Measured_Energy'] < (max_energy_hist * 0.05))

outage_days = dataset[mask_outage]
if len(outage_days) > 0:
    print(f"检测到 {len(outage_days)} 天疑似停机/故障数据，示例：")
    print(outage_days[['GHI', 'Measured_Energy', 'Rain']].head(3))
    print("...以上数据将被剔除。")
else:
    print("未检测到明显的停机数据。")

# 4. 剔除异常数据
dataset = dataset[~mask_outage]

print(f"清洗后剩余样本数: {len(dataset)}")

print("\n>>> 步骤3：训练 XGBoost 模型...")


feature_cols = ['GHI', 'DNI', 'DHI', 'Temp', 'Rain', 'CloudCover', 'Humidity', 'Month', 'DayOfYear']
X = dataset[feature_cols]
y = dataset['Measured_Energy']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=1000,      
    learning_rate=0.05,     
    max_depth=5,           
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# 训练
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

# 预测
y_pred = model.predict(X_test)
y_full_pred = model.predict(X) # 对所有数据进行回测



# 评估与可视化 
import os

save_dir = "results"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
print(f"\n>>> 图片将保存至文件夹: {os.path.abspath(save_dir)}")

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = np.mean(np.abs(y_test - y_pred))

print(f"\n{'='*30}")
print(f"全量数据模型评估 (Overall Metrics):")
print(f"R² Score: {r2:.4f}")
print(f"RMSE:     {rmse:.2f}")
print(f"MAE:      {mae:.2f}")
print(f"{'='*30}")

dataset['Predicted_Energy'] = y_full_pred

# 特征重要性 
plt.figure(figsize=(10, 6))
xgb.plot_importance(model, max_num_features=10, importance_type='weight', 
                    title='影响发电量的关键因素 (Feature Importance)', grid=False)
save_path = os.path.join(save_dir, "1_Feature_Importance.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close() 
print(f"已保存: {save_path}")

# 全量数据对比 
plt.figure(figsize=(14, 7))
plt.plot(dataset.index, dataset['Measured_Energy'], label='陆丰真实发电量(Measured)', color='#1f77b4', alpha=0.6) # 蓝色
plt.plot(dataset.index, dataset['Predicted_Energy'], label='预测结果 (XGBoost)', color='#d62728', linestyle='--', alpha=0.8) # 红色
plt.title(f"光伏发电量拟合总览 (R²={r2:.3f})", fontsize=14)
plt.xlabel("日期")
plt.ylabel("发电量 (kWh)")
plt.legend()
plt.grid(True, alpha=0.3)

save_path = os.path.join(save_dir, "2_Total_Fitting.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"已保存: {save_path}")

# 散点回归图 
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred, color='#1f77b4', alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2) # 45度对角线
plt.xlabel("实测值 (Actual)")
plt.ylabel("预测值 (Predicted)")
plt.title(f"预测准确度散点图 (R²={r2:.3f})")
plt.grid(True)

save_path = os.path.join(save_dir, "3_Scatter_Plot.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"已保存: {save_path}")

# 按月份分别绘图
print("\n>>> 正在生成每月详细对比图...")

for period, df_month in dataset.groupby(pd.Grouper(freq='M')):
    if len(df_month) < 1: continue 

    month_str = period.strftime('%Y-%m')

    if len(df_month) > 1: # 样本太少无法计算R2
        month_r2 = r2_score(df_month['Measured_Energy'], df_month['Predicted_Energy'])
        month_rmse = np.sqrt(mean_squared_error(df_month['Measured_Energy'], df_month['Predicted_Energy']))
        title_text = f"{month_str} 拟合详情 (R²={month_r2:.3f}, RMSE={month_rmse:.1f})"
    else:
        title_text = f"{month_str} 拟合详情"

    plt.figure(figsize=(12, 6))
    plt.plot(df_month.index, df_month['Measured_Energy'], label='实测 (Measured)', color='#1f77b4', marker='o', markersize=4)
    plt.plot(df_month.index, df_month['Predicted_Energy'], label='预测 (Predicted)', color='#d62728', linestyle='--', marker='x', markersize=4)
    
    plt.title(title_text, fontsize=14)
    plt.xlabel("日期")
    plt.ylabel("发电量 (kWh)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    import matplotlib.dates as mdates
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d日'))
    plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=2)) # 每隔2天显示一次

    filename = f"Monthly_Fit_{month_str}.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  - {filename} 已保存")

print("\n>>> 所有图片已生成完毕！请查看 'results' 文件夹。")