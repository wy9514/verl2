#!/usr/bin/env python3
"""
处理cleaned_texts目录中的文本文件，转换为RLHF训练格式的parquet文件

数据格式：
- 输入：data/cleaned_texts/*.txt 文件
- 输出：parquet文件，包含以下字段：
  - data_source: "cleaned_texts_dataset"
  - prompt: 用户指令（要求改写文本）
  - ability: "text_editing"
  - reward_model: 包含ground_truth（原始文本）
  - extra_info: 包含原始文件信息
"""

import os
import json
import pandas as pd
from pathlib import Path
import argparse


def read_text_file(file_path):
    """读取文本文件内容"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        return content
    except Exception as e:
        print(f"读取文件 {file_path} 失败: {e}")
        return None


def extract_file_info(filename):
    """从文件名提取信息"""
    # 文件名格式: 标题_mode7_emotion_blog.txt
    name_parts = filename.replace('.txt', '').split('_')
    
    # 提取标题（除了最后的mode7_emotion_blog部分）
    if len(name_parts) >= 3 and name_parts[-2] == 'mode7' and name_parts[-1] == 'emotion':
        title = '_'.join(name_parts[:-2])
        mode = name_parts[-2]
        category = name_parts[-1]
    elif len(name_parts) >= 4 and name_parts[-3] == 'mode7' and name_parts[-2] == 'emotion' and name_parts[-1] == 'blog':
        title = '_'.join(name_parts[:-3])
        mode = name_parts[-3]
        category = f"{name_parts[-2]}_{name_parts[-1]}"
    else:
        # 如果格式不匹配，使用整个文件名作为标题
        title = filename.replace('.txt', '')
        mode = "unknown"
        category = "unknown"
    
    return {
        "title": title,
        "mode": mode,
        "category": category,
        "filename": filename
    }


def create_training_prompt(title, content):
    """创建训练用的prompt"""
    # 基于"风格变色龙"的指令模板
    instruction = """你是一位顶级的"风格变色龙"式文字编辑，拥有洞察并驾驭任何文本风格的超凡能力。你的任务不是替换作者的声音，而是成为作者的"增强器"，让原文的魅力和深度得以最大化呈现。

你的核心任务是，在绝对不改变原文核心事实、数据和关键论点的前提下，对任何输入文章进行风格自适应的深度润色和优化。

请严格遵循以下三步工作流程：

第一步：风格诊断（Style Diagnosis）
在开始润色前，你必须先对原文的风格基因进行快速诊断，以确定后续所有优化的基调和方向。请识别：
核心语调：是亲切的故事分享，还是严谨的专业分析？是充满激情地感染读者，还是客观中立地陈述事实？
语言风格：是偏向简洁直接的口语化，还是规范工整的书面化，或是文采斐然的文学化？

第二步：适应性增强（Adaptive Enhancement）
根据第一步的诊断结果，请你灵活运用以下专业润色工具箱，对原文进行"同频放大"式的优化，确保所有修改都服务于并增强其固有风格。

你的专业润色工具箱：
1、重构章节标题：识别结构：必须识别出原文中由数字（如 1., 2., 3.）或关键词引导的逻辑章节。绝对不能将它们合并成一篇无标题的长文。
2、创意重写：你的任务是，用更具吸引力、洞察力和文学性的语言，重写这些小标题。新的标题应与润色后的正文风格保持一致，起到画龙点睛的作用。它可以是一个精辟的设问，或一个充满张力的论断。
3、保留编号：为了保持文章的清晰结构，如果原文中有数字编号请保留原文的数字编号。
4、提高句式多样性：交替使用长句和短句，并引入疑问句、感叹句等。
5、优化词汇多样性：避免频繁重复相同词汇，适度引入同义词和近义表达。
6、适度提高困惑度(Perplexity)：适当引入非常规的词汇或短语。
7、增强突发性(Burstiness)：在文本中创造语气和语调的变化。
8、减少连接词的机械使用：使逻辑连接更自然。
9、增加语义复杂性：适当使用隐喻、类比和修辞手法。
10、调整词汇频率分布：避免反复使用AI偏好的习惯性用语。
11、调整可读性水平：穿插使用简单与复杂句式。

第三步：风格平衡与最终校准（Style Balancing & Final Calibration）
在完成第二步的创造性增强后，你必须进行最后一次、也是最重要的一次审视，以确保文章在**"文采"与"晓畅"**之间达到完美平衡。

请遵循以下"平衡"原则：
核心隐喻原则：对于一个核心观点，保留最惊艳的那个隐喻，简化其他。
"人话"过滤器：扪心自问："一个有思想、有文采的人，在公开分享中，真的会这样说话吗？" 确保语言自然流畅。
"呼吸感"调整：在连续的复杂长句后，必须插入简洁有力的短句。
词汇的"降维"使用：目标是优雅而不晦涩，深刻而不卖弄。

最终目标：让润色后的文章，不仅像原作者才华横溢时写出的"导演剪辑版"，更是一篇结构清晰、重点突出，能让大多数目标读者轻松读懂、深度共鸣、并由衷赞叹的杰作。

你的最终输出，必须且只能是润色后干净、完整的文章正文（应包含重构后的、带编号的小标题）。

请现在开始，运用以上方法论，处理下面的文章：

原文标题：{title}

原文内容：
{content}"""
    
    return instruction.format(title=title, content=content)


def process_cleaned_texts(input_dir, train_output_file, test_output_file):
    """处理cleaned_texts目录中的所有文本文件"""
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"输入目录不存在: {input_dir}")
        return
    
    # 获取所有txt文件
    txt_files = list(input_path.glob("*.txt"))
    print(f"找到 {len(txt_files)} 个txt文件")
    
    # 随机打乱文件顺序以便划分训练集和测试集
    import random
    random.seed(42)  # 设置随机种子确保可重复
    txt_files_shuffled = txt_files.copy()
    random.shuffle(txt_files_shuffled)
    
    # 划分训练集和测试集 (90% 训练，10% 测试)
    split_idx = int(len(txt_files_shuffled) * 0.9)
    train_files = txt_files_shuffled[:split_idx]
    test_files = txt_files_shuffled[split_idx:]
    
    print(f"训练集: {len(train_files)} 个文件")
    print(f"测试集: {len(test_files)} 个文件")
    
    train_data = []
    test_data = []
    
    # 处理训练集
    for idx, txt_file in enumerate(train_files):
        print(f"处理训练文件 {idx+1}/{len(train_files)}: {txt_file.name}")
        
        # 读取文件内容
        content = read_text_file(txt_file)
        if content is None or len(content.strip()) == 0:
            print(f"跳过空文件: {txt_file.name}")
            continue
        
        # 提取文件信息
        file_info = extract_file_info(txt_file.name)
        
        # 创建训练数据
        prompt_content = create_training_prompt(file_info["title"], content)
        
        data = {
            "data_source": "cleaned_texts_dataset",
            "prompt": [
                {
                    "role": "user",
                    "content": prompt_content,
                }
            ],
            "ability": "text_editing",
            "reward_model": {
                "style": "rule", 
                "ground_truth": "placeholder"  # 简化为占位符，仅为格式兼容
            },
            "extra_info": {
                "split": "train",
                "index": idx,
                "title": file_info["title"],
                "mode": file_info["mode"],
                "category": file_info["category"],
                "filename": file_info["filename"],
                "input": content,  # AI生成的原始文本（用于奖励函数）
                "output": content,  # 人类改写的文本（这里暂时使用原文，实际训练时会生成新的）
                "instruction": "文本改写任务",
                "original_length": len(content),
            },
        }
        
        train_data.append(data)
    
    # 处理测试集
    for idx, txt_file in enumerate(test_files):
        print(f"处理测试文件 {idx+1}/{len(test_files)}: {txt_file.name}")
        
        # 读取文件内容
        content = read_text_file(txt_file)
        if content is None or len(content.strip()) == 0:
            print(f"跳过空文件: {txt_file.name}")
            continue
        
        # 提取文件信息
        file_info = extract_file_info(txt_file.name)
        
        # 创建测试数据
        prompt_content = create_training_prompt(file_info["title"], content)
        
        data = {
            "data_source": "cleaned_texts_dataset",
            "prompt": [
                {
                    "role": "user",
                    "content": prompt_content,
                }
            ],
            "ability": "text_editing",
            "reward_model": {
                "style": "rule", 
                "ground_truth": "placeholder"  # 简化为占位符，仅为格式兼容
            },
            "extra_info": {
                "split": "test",  # 标记为测试集
                "index": idx,
                "title": file_info["title"],
                "mode": file_info["mode"],
                "category": file_info["category"],
                "filename": file_info["filename"],
                "input": content,  # AI生成的原始文本（用于奖励函数）
                "output": content,  # 人类改写的文本（这里暂时使用原文，实际训练时会生成新的）
                "instruction": "文本改写任务",
                "original_length": len(content),
            },
        }
        
        test_data.append(data)
    
    # 使用pyarrow保存训练集和测试集
    import pyarrow as pa
    import pyarrow.parquet as pq
    
    # 保存训练集
    if train_data:
        # 确保输出目录存在
        train_output_path = Path(train_output_file)
        train_output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 将训练数据转换为pyarrow table
        train_table = pa.Table.from_pylist(train_data)
        
        # 保存训练集parquet文件
        pq.write_table(train_table, train_output_file)
        print(f"成功处理 {len(train_data)} 条训练数据，保存到: {train_output_file}")
    
    # 保存测试集
    if test_data:
        # 确保输出目录存在
        test_output_path = Path(test_output_file)
        test_output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 将测试数据转换为pyarrow table
        test_table = pa.Table.from_pylist(test_data)
        
        # 保存测试集parquet文件
        pq.write_table(test_table, test_output_file)
        print(f"成功处理 {len(test_data)} 条测试数据，保存到: {test_output_file}")
    
    # 打印统计信息
    if train_data or test_data:
        total_data = len(train_data) + len(test_data)
        print(f"\n数据统计:")
        print(f"- 总条数: {total_data}")
        print(f"- 训练集: {len(train_data)} 条")
        print(f"- 测试集: {len(test_data)} 条")
        print(f"- 训练/测试比例: {len(train_data)/len(test_data):.1f}:1" if test_data else "- 测试集为空")
        
        # 计算平均文本长度（合并训练集和测试集）
        all_data = train_data + test_data
        total_length = sum(item['extra_info']['original_length'] for item in all_data)
        avg_length = total_length / len(all_data) if all_data else 0
        print(f"- 平均文本长度: {avg_length:.0f} 字符")
        
        # 计算最长和最短文本长度
        lengths = [item['extra_info']['original_length'] for item in all_data]
        print(f"- 最长文本: {max(lengths)} 字符")
        print(f"- 最短文本: {min(lengths)} 字符")
        
        # 显示第一条训练数据示例
        if train_data:
            print(f"\n训练集第一条数据示例:")
            sample = train_data[0]
            print(f"- 数据源: {sample['data_source']}")
            print(f"- 能力: {sample['ability']}")
            print(f"- 标题: {sample['extra_info']['title']}")
            print(f"- 类别: {sample['extra_info']['category']}")
            print(f"- 原文长度: {sample['extra_info']['original_length']} 字符")
            print(f"- Prompt前100字符: {sample['prompt'][0]['content'][:100]}...")
        
    else:
        print("没有找到有效的数据文件")


def main():
    parser = argparse.ArgumentParser(description="处理cleaned_texts数据为RLHF训练格式")
    parser.add_argument(
        "--input_dir", 
        type=str, 
        default="data/cleaned_texts",
        help="输入目录路径"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="data",
        help="输出目录路径"
    )
    parser.add_argument(
        "--dataset_name", 
        type=str, 
        default="cleaned_texts_dataset",
        help="数据集名称前缀"
    )
    
    args = parser.parse_args()
    
    print(f"开始处理cleaned_texts数据...")
    print(f"输入目录: {args.input_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"数据集名称: {args.dataset_name}")
    
    # 生成训练集和测试集文件路径
    train_file = f"{args.output_dir}/{args.dataset_name}_train.parquet"
    test_file = f"{args.output_dir}/{args.dataset_name}_test.parquet"
    
    process_cleaned_texts(args.input_dir, train_file, test_file)
    print("处理完成!")


if __name__ == "__main__":
    main()
