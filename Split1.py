import pandas as pd
from tqdm import tqdm

# 读取BGL-500MB.csv文件
input_file = 'data/BGL-500MB/BGL-500MB.csv'
df = pd.read_csv(input_file)

# 处理正常日志 - 使用向量化操作
df_effective = df[df['label'] == 0].copy()

# 使用str.split和expand=True一次性分割所有列
split_effective = df_effective['log'].str.split(n=5, expand=True)
# 重命名列
split_effective.columns = ['timestamp', 'date', 'node_position', 'detail_time', 'node_position2', 'info']

# 直接使用split_effective，它已经是我们需要的格式
res_df = split_effective.copy()
res_df.to_csv('data/BGL-500MB/BGL-500MB-effective.csv', index=False)
print(f"正常日志数量: {len(res_df)}")

# 处理异常日志 - 使用向量化操作
df_error = df[df['label'] == 1].copy()

split_error = df_error['log'].str.split(n=6, expand=True)
split_error.columns = ['keyword', 'timestamp', 'date', 'node_position', 'detail_time', 'node_position2', 'info']

# 直接使用split_error
res_err_df = split_error.copy()
res_err_df.to_csv('data/BGL-500MB/BGL-500MB-error.csv', index=False)
print(f"异常日志数量: {len(res_err_df)}")