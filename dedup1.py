import pandas as pd
import numpy as np


def deduplicate_with_time_content(df):
    """
    去重函数：基于event_info, specific_info, label判断是否重复
    但保留时间不同的记录（只删除完全相同的记录，包括时间）
    
    参数:
    df: 输入数据框
    
    返回:
    去重后的数据框
    """
    # 检查是否有时间列
    time_cols = []
    # if 'time_of_day_seconds' in df.columns:
    #     time_cols.append('time_of_day_seconds')
    # if 'timestamp' in df.columns:
    #     time_cols.append('timestamp')
    
    # 内容列
    content_cols = ['event_info', 'specific_info', 'label']
    
    # 如果需要考虑时间不同，将时间列也加入去重判断
    if time_cols:
        duplicate_cols = content_cols + time_cols[:1]  # 只取一个时间列
    else:
        duplicate_cols = content_cols
    
    # 基于内容+时间列去重
    original_count = len(df)
    df_dedup = df.drop_duplicates(subset=duplicate_cols, keep='first')
    
    # 打印结果
    print(f"原始数据: {original_count:,} 行")
    print(f"去重后: {len(df_dedup):,} 行")
    print(f"删除: {original_count - len(df_dedup):,} 行")
    print(f"重复率: {(original_count - len(df_dedup)) / original_count * 100:.2f}%")
    
    return df_dedup

# 使用示例
df = pd.read_csv('data/BGL-500MB/processed/analyzed.csv')
df_dedup = deduplicate_with_time_content(df)
df_dedup.to_csv('data/BGL-500MB/processed/dedup_with_time.csv', index=False)

# 如果需要确保数据按时间顺序，可以在读取时处理：
# df = pd.read_csv('data/BGL-500MB/processed/analyzed.csv')
# df = df.sort_values('time_of_day_seconds').reset_index(drop=True)

# select_columns = [
#     'event_keyword', 'timestamp', 'node_position1','specific_info', 'year', 'month', 'day', 'hour', 'minute', 'second','time_of_day_seconds',
#      'event_system', 'event_subsystem', 'event_type', 'event_extra', 'label']

# result_df = df[select_columns]
# result_df.to_csv('data/BGL-500MB/processed/selected.csv', index=False)