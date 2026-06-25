# simple_neurobert_demo.py
import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def main():
    """主函数：极简命令行演示"""
    
    # 设置兼容性环境变量
    os.environ['NCCL_P2P_DISABLE'] = '1'
    os.environ['NCCL_IB_DISABLE'] = '1'
    
    # 1. 加载微调后的模型
    print("🧠 加载NeuroBERT微调模型...")
    model_path = './simple_fine_tuned_logs_classifier'
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        
        # 设置设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        
        print(f"✅ 模型加载完成 (设备: {device})")
        
        # 获取模型配置
        num_labels = model.config.num_labels
        id2label = getattr(model.config, 'id2label', {0: "正常", 1: "异常"})
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        print("请确保模型路径 './simple_fine_tuned_logs_classifier' 存在")
        return
    
    # 2. 启动交互式命令行
    print("\n" + "="*50)
    print("🧠 NeuroBERT日志分类演示")
    print("输入日志文本进行实时分类")
    print("输入 'quit' 或 'exit' 退出")
    print("="*50)
    
    while True:
        try:
            # 获取用户输入
            user_input = input("\n📝 请输入日志: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 再见!")
                break
            
            if not user_input:
                print("⚠️  输入不能为空")
                continue
            
            # 进行推理
            inputs = tokenizer(
                user_input,
                truncation=True,
                max_length=128,
                padding=True,
                return_tensors='pt'
            )
            
            # 移动到设备
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_class].item()
            
            # 获取标签
            label = id2label.get(predicted_class, f"类别{predicted_class}")
            
            # 显示结果
            print(f"\n📊 分类结果: {label}")
            print(f"📈 置信度: {confidence:.4f}")
            
            # 显示所有类别的概率
            print("📊 概率分布:")
            for i in range(num_labels):
                prob = probabilities[0][i].item()
                label_name = id2label.get(i, f"类别{i}")
                bar = "█" * int(prob * 20)
                print(f"  {label_name:10s}: {prob:.4f} {bar}")
                
        except KeyboardInterrupt:
            print("\n\n👋 程序已终止")
            break
        except Exception as e:
            print(f"❌ 推理出错: {e}")

if __name__ == "__main__":
    main()