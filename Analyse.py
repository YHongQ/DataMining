import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

BGL_effectivePath = 'data/BGL-500MB/BGL-500MB-effective.csv'
BGL_errorPath = 'data/BGL-500MB/BGL-500MB-error.csv'

def detect_anomalies_in_info(df, log_type="正常"):
    """
    检测info列中的异常情况
    """
    anomalies = []
    
    for idx, row in df.iterrows():
        info = str(row['info'])
        
        # 跳过空信息
        if not info or info.strip() == '':
            anomalies.append((idx, '信息缺失', info))
            continue
            
        # 检测单词重复 (连续重复的单词)
        word_repeat_pattern = r'\b(\w+)\s+\1\b'
        repeated_words = re.findall(word_repeat_pattern, info, re.IGNORECASE)
        if repeated_words:
            anomalies.append((idx, f'单词重复: {repeated_words}', info))
            
        # 检测字符重复 (连续重复的字符)
        char_repeat_pattern = r'(\w)\1{3,}'  # 同一个字符连续出现4次或更多
        repeated_chars = re.findall(char_repeat_pattern, info)
        if repeated_chars:
            anomalies.append((idx, f'字符重复: {repeated_chars}', info))
            
        # 检测信息过短 (可能信息不完整)
        words = info.split()
        if len(words) < 3:  # 如果少于3个单词，可能是信息不完整
            anomalies.append((idx, f'信息过短: {len(words)}个单词', info))
            
        # 检测异常字符 (非ASCII字符或特殊符号过多)
        non_ascii_chars = re.findall(r'[^\x00-\x7F]', info)
        if len(non_ascii_chars) > len(info) * 0.1:  # 如果非ASCII字符超过10%
            anomalies.append((idx, f'异常字符过多: {len(non_ascii_chars)}个', info))
            
        # 检测数字异常 (连续数字过长)
        long_numbers = re.findall(r'\d{10,}', info)  # 连续10位以上的数字
        if long_numbers:
            anomalies.append((idx, f'过长数字序列: {long_numbers}', info))
            
        # 检测格式异常 (包含异常的错误代码模式)
        error_patterns = [
            r'error\s+error',
            r'fail\s+fail',
            r'null\s+null',
            r'undefined\s+undefined'
        ]
        for pattern in error_patterns:
            if re.search(pattern, info, re.IGNORECASE):
                anomalies.append((idx, f'格式异常: {pattern}', info))
                break
                
    return anomalies

def analyze_info_patterns(df, log_type="正常"):
    """
    分析info列的模式统计
    """
    print(f"\n=== {log_type}日志信息分析 ===")
    
    # 基本信息统计
    info_lengths = df['info'].str.len()
    word_counts = df['info'].str.split().str.len()
    
    print(f"总日志数: {len(df)}")
    print(f"信息平均长度: {info_lengths.mean():.2f} 字符")
    print(f"信息平均单词数: {word_counts.mean():.2f}")
    print(f"最短信息: {info_lengths.min()} 字符")
    print(f"最长信息: {info_lengths.max()} 字符")
    
    # 检测异常
    anomalies = detect_anomalies_in_info(df, log_type)
    
    print(f"\n检测到的异常数量: {len(anomalies)}")
    
    # 按异常类型统计
    anomaly_types = Counter([anomaly[1].split(':')[0] for anomaly in anomalies])
    for anomaly_type, count in anomaly_types.most_common():
        print(f"  {anomaly_type}: {count} 条")
    
    return anomalies

def visualize_analysis(df_normal, df_error, normal_anomalies, error_anomalies):
    """
    可视化分析结果
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 10))
    
    # 正常日志信息长度分布
    normal_lengths = df_normal['info'].str.len()
    axes[0].hist(normal_lengths, bins=50, alpha=0.7, color='blue')
    axes[ 0].set_title('Normal Log Info Length Distribution')
    axes[0].set_xlabel('Information Length (Characters)')
    axes[ 0].set_ylabel('Frequency')
    
    # 异常日志信息长度分布
    error_lengths = df_error['info'].str.len()
    axes[1].hist(error_lengths, bins=50, alpha=0.7, color='red')
    axes[1].set_title('Abnormal Log Info Length Distribution')
    axes[1].set_xlabel('Information Length (Characters)')
    axes[1].set_ylabel('Frequency')
    
    
    plt.tight_layout()
    plt.savefig('data/BGL-500MB/log_info_analysis.png', dpi=300, bbox_inches='tight')
    # plt.show()

def save_anomalies_to_file(anomalies, filename, log_type):
    """
    将检测到的异常保存到文件
    """
    if anomalies:
        df_anomalies = pd.DataFrame(anomalies, columns=['原始索引', '异常类型', '信息内容'])
        df_anomalies.to_csv(filename, index=False)
        print(f"{log_type}日志异常已保存到: {filename}")
    else:
        print(f"{log_type}日志中未发现异常")

# 主程序
def main():
    # 读取之前处理好的文件
    print("读取日志文件...")
    df_normal = pd.read_csv(BGL_effectivePath)
    df_error = pd.read_csv(BGL_errorPath)
    
    # 分析正常日志
    print("\n分析正常日志...")
    normal_anomalies = analyze_info_patterns(df_normal, "正常")
    
    # 分析异常日志  
    print("\n分析异常日志...")
    error_anomalies = analyze_info_patterns(df_error, "异常")
    
    # 保存检测到的异常
    save_anomalies_to_file(normal_anomalies, 'data/BGL-500MB/normal_log_anomalies.csv', '正常')
    save_anomalies_to_file(error_anomalies, 'data/BGL-500MB/error_log_anomalies.csv', '异常')
    
    # 显示一些异常示例
    if normal_anomalies:
        print(f"\n正常日志中的异常示例 (前5条):")
        for i, (idx, anomaly_type, info) in enumerate(normal_anomalies[:5]):
            print(f"  {i+1}. 索引{idx}: {anomaly_type}")
            print(f"     信息: {info[:100]}...")
    
    if error_anomalies:
        print(f"\n异常日志中的异常示例 (前5条):")
        for i, (idx, anomaly_type, info) in enumerate(error_anomalies[:5]):
            print(f"  {i+1}. 索引{idx}: {anomaly_type}")
            print(f"     信息: {info[:100]}...")
    
    # 可视化分析结果
    print("\n生成可视化图表...")
    visualize_analysis(df_normal, df_error, normal_anomalies, error_anomalies)
    
    print("\n分析完成!")

if __name__ == "__main__":
    print("开始分析BGL-500MB数据集...")
    main()