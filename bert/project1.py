# !pip install transformers datasets torch scikit-learn pandas
import os
os.environ['NCCL_P2P_DISABLE'] = '1'
os.environ['NCCL_IB_DISABLE'] = '1'
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')


def compute_metrics(eval_pred):

    predictions, labels = eval_pred
    print(f"[DEBUG] predictions形状: {predictions.shape}")
    print(f"[DEBUG] labels形状: {labels.shape}")
    
    if len(predictions.shape) == 2 and predictions.shape[1] > 1:
        predictions = np.argmax(predictions, axis=1)
    elif len(predictions.shape) == 1:
        pass
    else:
        raise ValueError(f"无法处理的predictions形状: {predictions.shape}")
    
    if len(labels.shape) > 1:
        labels = labels.flatten()
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='macro', zero_division=0
    )
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    for class_id in sorted(set(labels)):
        if str(class_id) in report:
            class_report = report[str(class_id)]
            metrics[f'class_{class_id}_precision'] = class_report['precision']
            metrics[f'class_{class_id}_recall'] = class_report['recall']
            metrics[f'class_{class_id}_f1'] = class_report['f1-score']
            metrics[f'class_{class_id}_support'] = class_report['support']
    
    if 'macro avg' in report:
        metrics['macro_avg_precision'] = report['macro avg']['precision']
        metrics['macro_avg_recall'] = report['macro avg']['recall']
        metrics['macro_avg_f1'] = report['macro avg']['f1-score']
    
    if 'weighted avg' in report:
        metrics['weighted_avg_precision'] = report['weighted avg']['precision']
        metrics['weighted_avg_recall'] = report['weighted avg']['recall']
        metrics['weighted_avg_f1'] = report['weighted avg']['f1-score']
    return metrics



class LogDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # 使用tokenizer对文本进行编码
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 移除非必要的batch维度
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }
        return item


def prepare_datasets(file_path='data/BGL-500MB/BGL-500MB.csv', 
                     model_path='./Model',
                     test_size=0.15, 
                     val_size=0.15,
                     random_state=234):

    # 读取数据
    print(f"读取数据: {file_path}")
    data = pd.read_csv(file_path)
    
    required_columns = ['log', 'label']
    missing_cols = [col for col in required_columns if col not in data.columns]
    if missing_cols:
        raise ValueError(f"CSV文件缺少必要的列: {missing_cols}")
    

    print("划分数据集...")
    
    train_val_df, test_df = train_test_split(
        data, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=data['label']
    )
    val_relative_size = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df, 
        test_size=val_relative_size, 
        random_state=random_state, 
        stratify=train_val_df['label']
    )
    print(f"数据集大小:")
    print(f"  训练集: {len(train_df)} 条样本")
    print(f"  验证集: {len(val_df)} 条样本")
    print(f"  测试集: {len(test_df)} 条样本")
    
    # 类别分布
    print(f"\n类别分布:")
    print(f"  训练集 - 正常(0): {sum(train_df['label']==0)}, 异常(1): {sum(train_df['label']==1)}")
    print(f"  验证集 - 正常(0): {sum(val_df['label']==0)}, 异常(1): {sum(val_df['label']==1)}")
    print(f"  测试集 - 正常(0): {sum(test_df['label']==0)}, 异常(1): {sum(test_df['label']==1)}")
    
    print(f"\n加载tokenizer...")
    if os.path.exists(model_path):
        print(f"从本地加载tokenizer: {model_path}")
        tokenizer = BertTokenizer.from_pretrained(model_path)
    else:
        print(f"本地模型不存在: {model_path}")
        print("使用bert-base-chinese作为替代...")
        tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        model_path = 'bert-base-chinese' 
    
    print("创建数据集对象...")
    train_dataset = LogDataset(
        texts=train_df['log'].tolist(),
        labels=train_df['label'].tolist(),
        tokenizer=tokenizer
    )
    
    val_dataset = LogDataset(
        texts=val_df['log'].tolist(),
        labels=val_df['label'].tolist(),
        tokenizer=tokenizer
    )
    
    test_dataset = LogDataset(
        texts=test_df['log'].tolist(),
        labels=test_df['label'].tolist(),
        tokenizer=tokenizer
    )
    
    return train_dataset, val_dataset, test_dataset, tokenizer, model_path


def train_and_evaluate():
    
    print("=" * 60)
    print("Hugging Face Transformers - BERT日志分类微调")
    print("=" * 60)
    
    data_path = 'data/BGL-500MB/BGL-500MB.csv'
    local_model_path = './Model' 
    
    print("\n1. 准备数据集...")
    try:
        train_dataset, val_dataset, test_dataset, tokenizer, model_path = prepare_datasets(
            file_path=data_path,
            model_path=local_model_path
        )
    except Exception as e:
        print(f"准备数据集时出错: {e}")
        return None, None
    print(f"\n2. 加载模型: {model_path}")
    try:
        model = BertForSequenceClassification.from_pretrained(
            model_path,
            num_labels=2,  # 二分类
            id2label={0: "正常", 1: "异常"},
            label2id={"正常": 0, "异常": 1}
        )
        print(f"模型加载成功: {model_path}")
    except Exception as e:
        print(f"加载模型失败: {e}")
        return None, None
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    print("\n3. 设置训练参数...")
    
    output_dir = './logs_classification_results'
    os.makedirs(output_dir, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=output_dir,  
        overwrite_output_dir=True,  
        

        num_train_epochs=10,  
        per_device_train_batch_size=512,  
        per_device_eval_batch_size=512,  # 评估批次大小
        
        # 优化器参数
        learning_rate=2e-5,  
        weight_decay=0.01,  
        warmup_steps=100,  
        
        evaluation_strategy="epoch", 
        save_strategy="epoch", 
        save_total_limit=2,  
        load_best_model_at_end=True,  
        metric_for_best_model="f1",  
        greater_is_better=True, 
        
        logging_dir='./logs',  
        logging_steps=50,  
        report_to="none", 
        fp16=torch.cuda.is_available(),  # 如果GPU可用则使用混合精度训练
        dataloader_num_workers=4 if torch.cuda.is_available() else 0,  # 数据加载器工作进程数
        seed=42,  # 随机种子
    )
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    print("\n4. 创建Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    print("\n5. 开始训练模型...")
    print(f"训练配置:")
    print(f"  训练轮数: {training_args.num_train_epochs}")
    print(f"  批次大小: {training_args.per_device_train_batch_size}")
    print(f"  学习率: {training_args.learning_rate}")
    print(f"  训练样本数: {len(train_dataset)}")
    print(f"  验证样本数: {len(val_dataset)}")
    
    try:
        # 开始训练
        train_result = trainer.train()
        
        # 保存训练结果
        trainer.save_model()
        tokenizer.save_pretrained(output_dir)
        
        # 保存训练指标
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        
        print("\n训练完成!")
        print(f"最终训练损失: {train_result.training_loss:.4f}")
        
    except Exception as e:
        print(f"训练过程中出错: {e}")
        return None, None
    
    print("\n6. 在测试集上评估模型...")
    print(f"测试集大小: {len(test_dataset)}")
    eval_results = trainer.evaluate(test_dataset)
    print("\n" + "=" * 60)
    print("测试集评估结果:")
    print("=" * 60)
    for key, value in eval_results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    print("\n7. 保存最终模型...")
    final_model_dir = './fine_tuned_logs_classifier'
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)
    model.config.save_pretrained(final_model_dir)
    
    print(f"模型已保存到: {final_model_dir}")
    print("\n" + "=" * 60)
    print("BERT日志分类微调流程完成!")
    print("=" * 60)
    
    return trainer, eval_results

# ============ 单独运行函数 ============
def simple_train_evaluate():
    print("=" * 60)
    print("简化版 - BERT日志分类微调")
    print("=" * 60)
    
    print("\n1. 准备数据...")
    data_path = 'data/BGL-500MB/BGL-500MB.csv'
    local_model_path = './Model'
    
    try:
        train_dataset, val_dataset, test_dataset, tokenizer, model_path = prepare_datasets(
            file_path=data_path,
            model_path=local_model_path
        )
    except Exception as e:
        print(f"准备数据失败: {e}")
        return None
    
    print(f"\n2. 加载模型: {model_path}")
    model = BertForSequenceClassification.from_pretrained(
        model_path,
        num_labels=2
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"使用设备: {device}")
    
    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1024, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss()
    print("\n3. 开始训练...")
    num_epochs = 5
    from tqdm import tqdm
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        train_loop = tqdm(enumerate(train_loader), 
                        total=len(train_loader), 
                        desc=f'Epoch {epoch+1}/{num_epochs}',
                        bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}', # 自定义样式
                        leave=True)
        
        for batch_idx, batch in train_loop:
            # 移动数据到设备
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids=input_ids, 
                        attention_mask=attention_mask, 
                        labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            

            current_avg_loss = total_loss / (batch_idx + 1)
            
            current_lr = optimizer.param_groups[0]['lr']
            
            train_loop.set_postfix({
                'loss': f'{loss.item():.4f}',           # 当前batch损失
                'avg_loss': f'{current_avg_loss:.4f}',  # 累计平均损失
                'lr': f'{current_lr:.2e}'               # 学习率
            })
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs} 完成, 平均损失: {avg_loss:.4f}\n")

    print("\n 训练完成!")

    print("\n4. 在测试集上评估...")
    test_loader = DataLoader(test_dataset, batch_size=1024, shuffle=False)
    
    model.eval()
    all_predictions = []
    all_labels = []
    from tqdm import tqdm
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="评估测试集"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, 
                          attention_mask=attention_mask)
            
            predictions = torch.argmax(outputs.logits, dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算指标
    metrics = compute_metrics((np.array(all_predictions), np.array(all_labels)))
    
    print("\n" + "=" * 60)
    print("测试集评估结果:")
    print("=" * 60)
    
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    # csv 保存结果
    import pandas as pd
    results_df = pd.DataFrame([metrics])
    results_df.to_csv('logs_classification_results/test_results.csv', index=False)
    print("\n测试结果已保存到 test_results.csv")
    
    # 保存模型
    print("\n5. 保存模型...")
    final_model_dir = './simple_fine_tuned_logs_classifier'
    model.save_pretrained(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)
    print(f"模型已保存到: {final_model_dir}")
    
    return model, metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='BERT日志分类微调')
    parser.add_argument('--mode', type=str, default='simple', 
                       choices=['full', 'simple'], 
                       help='运行模式: full=使用Trainer训练, simple=简化版训练')
    
    args = parser.parse_args()
    if args.mode == 'full':     
        trainer, results = train_and_evaluate()
        if trainer is not None:
            print("\n完整训练流程执行成功!")
    else:  # simple模式
        print("=" * 60)
        print("开始简化训练流程...")
        print("=" * 60)
        model, results = simple_train_evaluate()
        if model is not None:
                print("\n简化训练流程执行成功!")
