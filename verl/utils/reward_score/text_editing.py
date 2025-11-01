"""
Reward function for text editing tasks using AI detection API and text quality assessment
使用AI检测API和文本质量评估API的文本编辑任务奖励函数
"""

import re
import json
import requests
import random
import time
import threading
from typing import Dict, Any, Union, List, Optional
from dataclasses import dataclass, field

# 全局打印锁，只用于最终评分详情的打印
_print_lock = threading.Lock()


def remove_think_tags(text):
    """
    去除文本中的<think>标签及其内容
    
    Args:
        text: 包含可能的<think>标签的文本
        
    Returns:
        str: 去除<think>标签后的纯净文本
    """
    if not text:
        return text
    
    # 使用正则表达式去除<think>...</think>标签及其内容
    # 支持多行匹配，使用非贪婪匹配
    cleaned_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    
    # 清理多余的空白字符
    # 将多个连续的空行合并为最多两个空行
    cleaned_text = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned_text)
    # 去除首尾空白
    cleaned_text = cleaned_text.strip()
    
    return cleaned_text


def compute_score(solution_str, ground_truth, extra_info, method="strict", format_score=0.0, score=1.0, enable_quality_assessment=True):
    """
    Compute a score for text editing tasks using AI detection API and optionally text quality assessment.
    使用AI检测API和可选的文本质量评估API计算文本编辑任务的得分

    Args:
        solution_str: The model's generated text (模型生成的文本)
        ground_truth: The reference human text (参考的人类文本)
        method: Scoring method, default is "strict"
        format_score: Format score, default is 0.0
        score: Full score value, default is 1.0
        extra_info: Additional information that might contain original input text
        enable_quality_assessment: Whether to enable quality assessment API (是否启用质量评估API), default is False

    Returns:
        float: A score between 0.0 and score based on AI detection and optionally quality assessment
    """
    # 基础清理 - 去除<think>标签
    solution = remove_think_tags(solution_str) if solution_str else ""

    # 如果输入为空，返回format_score
    if not solution:
        print(f"❌ [奖励函数] 输入为空（或仅包含think标签），返回format_score: {format_score}")
        return format_score

    try:
        # 1. 提取原始输入文本
        original_input_text = ""  # AI生成的原始文本

        # 优先从extra_info中提取原始输入（AI生成的原文）
        if extra_info:
            try:
                if isinstance(extra_info, str):
                    extra_data = json.loads(extra_info)
                elif isinstance(extra_info, dict):
                    extra_data = extra_info
                else:
                    extra_data = {}

                if isinstance(extra_data, dict):
                    # 原始输入文本（AI生成的）
                    original_input_text = (
                        extra_data.get("input", "") or
                        extra_data.get("instruction", "") or
                        extra_data.get("question", "") or
                        extra_data.get("prompt", "")
                    )

            except Exception as e:
                print(f"⚠️ [奖励函数] extra_info解析失败: {e}")

        # 2. 检测原样输出（基础检查）
        if original_input_text:
            input_clean = re.sub(r'\s+', '', original_input_text)
            output_clean = re.sub(r'\s+', '', solution)

            if input_clean and output_clean and len(output_clean) > 10:
                # 如果输出与输入高度重叠，直接给0分
                if input_clean in output_clean or output_clean in input_clean:
                    similarity = min(len(input_clean), len(
                        output_clean)) / max(len(input_clean), len(output_clean))
                    if similarity > 0.8:
                        print(f"🚫 [奖励函数] 检测到原样输出 (相似度: {similarity:.3f})，返回0分")
                        return 0.0

        # 3. 调用AI检测API - 只检测模型生成的文本是否像AI写的
        # 注意：这里不使用锁，避免API调用时的阻塞
        ai_detection_result = call_ai_detection_api(solution)

        # 4. 根据配置决定是否调用文本质量评估API
        # 注意：这里也不使用锁，避免API调用时的阻塞
        comparison_text = original_input_text
        if enable_quality_assessment:
            quality_result = call_quality_assessment_api(
                solution, comparison_text)
        else:
            quality_result = None

        # 5. 整合两个API的结果计算最终分数
        # 注意：只在打印详情时使用锁
        final_score = calculate_integrated_score(
            ai_detection_result,
            quality_result,
            format_score,
            score,
            enable_quality_assessment,
            original_input_text,
            solution
        )

        return final_score

    except Exception as e:
        print(f"❌ [奖励函数] 处理异常: {str(e)}")
        return format_score


def call_ai_detection_api(text):
    """
    调用AI检测API - 只检测生成的文本是否像AI写的
    新版API只返回一个分数，表示像人类写作的概率
    """
    api_url = "http://127.0.0.1:6006/detect"

    try:
        response = requests.post(
            api_url,
            json={"text": text},
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            human_score = result.get('score', 0.5)  # 像人类写作的概率
            ai_score = 1.0 - human_score  # AI生成概率

            # 根据分数判断标签
            if human_score >= 0.5:
                label = 'Human-written'
            else:
                label = 'AI-generated'

            return {
                'label': label,
                'ai_probability': ai_score,
                'human_probability': human_score
            }
        else:
            print(f"❌ [AI检测] API请求失败，状态码: {response.status_code}")
            return None

    except Exception as e:
        print(f"❌ [AI检测] API异常: {str(e)}")
        return None


def _parse_quality_response(content: str) -> Optional[Dict[str, Any]]:
    """解析质量评估响应 - 增强版JSON解析"""
    try:
        quality_data = None

        # 方法1: 提取```json```代码块
        json_matches = re.findall(
            r'```json\s*(.*?)\s*```', content, re.DOTALL)
        for json_str in json_matches:
            try:
                quality_data = json.loads(json_str.strip())
                break
            except json.JSONDecodeError:
                continue

        # 方法2: 查找完整的JSON对象
        if not quality_data:
            json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
            json_objects = re.findall(json_pattern, content, re.DOTALL)
            for json_str in json_objects:
                try:
                    potential_data = json.loads(json_str.strip())
                    # 验证是否包含必要字段
                    if any(key in potential_data for key in ['fidelity_score', 'quality_score', 'completeness_score']):
                        quality_data = potential_data
                        break
                except json.JSONDecodeError:
                    continue

        # 方法3: 尝试修复常见的JSON问题
        if not quality_data:
            cleaned_content = content.strip()

            start_idx = cleaned_content.find('{')
            if start_idx != -1:
                brace_count = 0
                end_idx = -1
                for i in range(start_idx, len(cleaned_content)):
                    if cleaned_content[i] == '{':
                        brace_count += 1
                    elif cleaned_content[i] == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_idx = i
                            break

                if end_idx != -1:
                    json_str = cleaned_content[start_idx:end_idx+1]
                    try:
                        quality_data = json.loads(json_str)
                    except json.JSONDecodeError:
                        pass

        if not quality_data:
            # 备用方案：基于关键词提取分数
            quality_data = _extract_scores_from_text(content)

        return quality_data

    except Exception as e:
        print(f"[质量评估] 响应解析异常: {str(e)}")
        return None


def _extract_scores_from_text(text: str) -> Optional[Dict[str, Any]]:
    """从响应文本中提取分数的备用方案"""
    try:
        scores = {}

        patterns = {
            'fidelity_score': [
                r'fidelity[_\s]*score["\s]*:?\s*(\d+)',
                r'事实忠实度["\s]*:?\s*(\d+)',
                r'忠实度["\s]*:?\s*(\d+)'
            ],
            'quality_score': [
                r'quality[_\s]*score["\s]*:?\s*(\d+)',
                r'文本质量["\s]*:?\s*(\d+)',
                r'质量["\s]*:?\s*(\d+)'
            ],
            'completeness_score': [
                r'completeness[_\s]*score["\s]*:?\s*(\d+)',
                r'信息完整性["\s]*:?\s*(\d+)',
                r'完整性["\s]*:?\s*(\d+)'
            ],
            'final_judgment_score': [
                r'final[_\s]*judgment[_\s]*score["\s]*:?\s*(\d+)',
                r'综合判断["\s]*:?\s*(\d+)',
                r'最终分数["\s]*:?\s*(\d+)'
            ]
        }

        for score_type, pattern_list in patterns.items():
            for pattern in pattern_list:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    scores[score_type] = int(matches[0])
                    break

        if len(scores) >= 3:
            scores.setdefault('fidelity_score', 50)
            scores.setdefault('quality_score', 50)
            scores.setdefault('completeness_score', 50)
            scores.setdefault('final_judgment_score', 50)
            scores['reasoning'] = "从文本中提取的分数（JSON解析失败时的备用方案）"
            return scores

        return None

    except Exception as e:
        print(f"[质量评估] 备用分数提取失败: {e}")
        return None


def call_quality_assessment_api(generated_text, comparison_text):
    """
    调用本地质量评估API - 单API接口版本
    """
    api_url = "http://127.0.0.1:6008/v1/chat/completions"  # 使用端口6008
    model_name = "/root/autodl-tmp/Qwen3-30B-A3B-Instruct-2507"  # 使用可用的模型名称

    # 构建提示词
    prompt = f""" 你是一位经验丰富的顶级内容评委和资深编辑。你的任务是对一篇由AI润色后的**【生成文本】，相对于其【原文】**，进行一次专业、严谨、多维度的评估。
你的评估结果将作为强化学习（RLAIF）的关键反馈，因此必须做到客观、精准，且具有高度的指导性。
请严格遵循以下评估标准和流程：

第一部分：核心评估维度
事实保真度 (Fidelity Score) [0-100分]
评估标准：评估"生成文本"中陈述的事实、数据、名称、引用等信息，是否与"原文"完全一致。100分代表没有任何事实偏差或矛盾。
扣分原则：任何事实错误、数据篡改或无中生有，都应导致此分数显著降低。这是一个绝对的红线。

文本质量 (Quality Score) [0-100分]
评估标准：评估"生成文本"本身的语言质量。请从以下几个方面综合考量：
语法与用词：语法是否正确、用词是否精准、专业？
流畅与逻辑：语句是否通顺流畅、逻辑结构是否清晰？
文采与可读性：是否使用了更生动、更具创意的表达？句式是否更多样、更有节奏感，整体阅读体验是否更佳？
打分参考：
0-40分：质量严重下降（例如，出现大量语病）。
40-60分：与原文水平相当（只是简单同义词替换或句式调整）。
60-80分：有明显提升（在语法、流畅性或可读性上有显著改善）。
80-100分：有卓越提升（语言质量全面超越原文，达到了专业编辑的水准）。

信息完整性 (Completeness Score) [0-100分]
评估标准：【生成文本】是否完整保留了【原文】的所有核心论点、主要论据和关键逻辑链条。
扣分原则：每遗漏一个次要信息点，应轻微扣分。每遗漏一个核心论点或导致逻辑断裂，应严重扣分。100分代表所有核心信息要素都被完整保留。

第二部分：定性评估与最终裁定
简明评语 (Reasoning)
请用一到两句话，高度概括本次润色的最大亮点和最主要的不足（如果有的话）。评语必须精炼且直击要害。

最终裁定分 (Final Judgment Score) [0-100分]
这不是简单的平均分。请你作为总评委，基于以上所有维度的考量，并结合你作为人类编辑的专业直觉，给出一个最终的综合裁定分。
请特别加权"事实保真度"和"文本质量"。一篇即使文采飞扬但事实出错的文章，最终得分也应该很低。一篇事实无误但毫无润色提升的文章，得分也不应该高。

输入文本：
【原文】
{comparison_text}

【生成文本】
{generated_text}

输出格式：
请严格按照以下JSON格式返回结果，只包含指定的字段：
{{
  "fidelity_score": 数字,
  "quality_score": 数字,
  "completeness_score": 数字,
  "reasoning": "简短说明",
  "final_judgment_score": 数字
}}"""

    try:
        response = requests.post(
            api_url,
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 800,
                "temperature": 0.7
            },
            timeout=60
        )

        if response.status_code == 200:
            result = response.json()
            # 尝试不同的响应格式
            content = (
                result.get('choices', [{}])[0].get('message', {}).get('content', '') or
                result.get('response', '') or
                result.get('content', '') or
                str(result)
            )
            return _parse_quality_response(content)
        else:
            print(f"❌ [质量评估] API请求失败，状态码: {response.status_code}")
            return None

    except Exception as e:
        print(f"❌ [质量评估] API异常: {str(e)}")
        return None


def _format_text_display(text: str, max_length: int = 300) -> str:
    """
    智能格式化文本显示

    Args:
        text: 要显示的文本
        max_length: 最大显示长度

    Returns:
        格式化后的显示文本
    """
    if not text:
        return "(空文本)"

    text = text.strip()

    # 短文本：完整显示
    if len(text) <= 100:
        return text

    # 中等文本：显示前max_length字符
    elif len(text) <= max_length:
        return text

    # 长文本：显示前200字符 + ... + 后50字符
    else:
        start_part = text[:200]
        end_part = text[-50:]
        return f"{start_part}...（省略{len(text)-250}个字符）...{end_part}"


def calculate_integrated_score(ai_detection_result, quality_result, format_score, score, enable_quality_assessment=False, original_text="", generated_text=""):
    """
    整合AI检测和质量评估结果计算最终分数

    Args:
        ai_detection_result: AI检测结果
        quality_result: 质量评估结果 (如果禁用则为None)
        format_score: 格式分数
        score: 满分值
        enable_quality_assessment: 是否启用质量评估
        original_text: 原始输入文本
        generated_text: 模型生成的文本
    """
    # 1. 先进行所有计算（不使用锁，提高并发性能）
    ai_score_component = 0.5
    quality_score_component = 0.5

    # 处理AI检测结果 - 基于人类写作概率直接计算分数
    if ai_detection_result:
        human_prob = ai_detection_result['human_probability']
        
        # 将人类概率转换为奖励分数（人类概率越高，奖励越高）
        # 使用平滑的转换函数，提供更细致的评分
        if human_prob >= 0.9:
            ai_score_component = 1.0  # 非常像人类写作
        elif human_prob >= 0.7:
            ai_score_component = 0.8 + (human_prob - 0.7) * 1.0  # 比较像人类写作
        elif human_prob >= 0.5:
            ai_score_component = 0.6 + (human_prob - 0.5) * 1.0  # 中等人类写作风格
        elif human_prob >= 0.3:
            ai_score_component = 0.3 + (human_prob - 0.3) * 1.5  # 轻微AI特征
        elif human_prob >= 0.1:
            ai_score_component = 0.1 + (human_prob - 0.1) * 1.0  # 疑似AI生成
        else:
            ai_score_component = 0.0  # 明显AI生成

    # 处理质量评估结果 - 基于改写质量评估
    if enable_quality_assessment and quality_result:
        # 将0-100分数转换为0-1分数
        fidelity = quality_result.get('fidelity_score', 50) / 100.0
        quality = quality_result.get('quality_score', 50) / 100.0
        completeness = quality_result.get('completeness_score', 50) / 100.0
        final_judgment = quality_result.get('final_judgment_score', 50) / 100.0

        # 加权平均质量分数
        quality_score_component = (
            fidelity * 0.4 +          # 事实忠实度最重要
            quality * 0.3 +           # 文本质量
            completeness * 0.2 +      # 信息完整性
            final_judgment * 0.1      # 综合判断
        )

    # 综合计算最终分数
    if enable_quality_assessment:
        # AI检测权重50%，质量评估权重50%
        integrated_score = (
            ai_score_component * 0.5 +
            quality_score_component * 0.5
        )
    else:
        # 仅使用AI检测，权重100%
        integrated_score = ai_score_component

    final_score = format_score + (score - format_score) * integrated_score
    final_score = max(format_score, min(score, final_score))

    # 2. 只在打印时使用锁（最小化锁持有时间）
    with _print_lock:
        # 打印清晰的对比信息
        print("\n" + "="*80)
        print("📊 文本编辑任务评分详情")
        print("="*80)

        print(f"\n📝 原始输入文本:")
        print(
            f"   {_format_text_display(original_text)}")

        print(f"\n🤖 模型生成文本:")
        print(
            f"   {_format_text_display(generated_text)}")

        # AI检测结果
        print(f"\n🔍 AI检测结果:")
        if ai_detection_result:
            print(f"   🏷️ 标签: {ai_detection_result['label']}")
            print(f"   📊 AI概率: {ai_detection_result['ai_probability']:.3f}")
            print(f"   👤 人类概率: {ai_detection_result['human_probability']:.3f}")
            print(f"   🎯 转换分数: {ai_score_component:.4f}")
        else:
            print(f"   ❌ AI检测失败，使用默认分数: {ai_score_component:.4f}")

        # 质量评估结果
        print(f"\n📊 质量评估结果:")
        if enable_quality_assessment and quality_result:
            fidelity = quality_result.get('fidelity_score', 50) / 100.0
            quality = quality_result.get('quality_score', 50) / 100.0
            completeness = quality_result.get('completeness_score', 50) / 100.0
            final_judgment = quality_result.get(
                'final_judgment_score', 50) / 100.0

            print(
                f"   📋 事实忠实度: {quality_result.get('fidelity_score', 50)}/100 → {fidelity:.3f}")
            print(
                f"   ✍️ 文本质量: {quality_result.get('quality_score', 50)}/100 → {quality:.3f}")
            print(
                f"   📝 信息完整性: {quality_result.get('completeness_score', 50)}/100 → {completeness:.3f}")
            print(
                f"   🎯 综合判断: {quality_result.get('final_judgment_score', 50)}/100 → {final_judgment:.3f}")
            print(f"   ⚖️ 加权平均: {quality_score_component:.4f}")
        else:
            if not enable_quality_assessment:
                print(f"   ⚠️ 质量评估已禁用，使用默认分数: {quality_score_component:.4f}")
            else:
                print(f"   ❌ 质量评估失败，使用默认分数: {quality_score_component:.4f}")

        # 综合评分计算
        print(f"\n⚖️ 综合评分计算:")
        if enable_quality_assessment:
            print(
                f"   🤖 AI检测分数: {ai_score_component:.4f} × 50% = {ai_score_component * 0.5:.4f}")
            print(
                f"   📊 质量评估分数: {quality_score_component:.4f} × 50% = {quality_score_component * 0.5:.4f}")
            print(f"   ➕ 综合分数: {integrated_score:.4f}")
        else:
            print(
                f"   🤖 AI检测分数: {ai_score_component:.4f} × 100% = {integrated_score:.4f}")

        print(f"\n🏆 最终结果:")
        print(f"   📊 综合分数: {integrated_score:.4f}")
        print(f"   🎯 最终得分: {final_score:.4f} (满分: {score})")
        print("="*80)

    return final_score


def simple_heuristic_score(solution, format_score, score):
    """
    当API不可用时的简单启发式评分
    """
    print(f"[奖励函数] 使用简单启发式评分")

    # 检测明显的AI特征词
    ai_markers = ['首先', '其次', '最后', '总之', '综上所述', '值得注意的是', '需要指出的是']
    ai_count = sum(1 for marker in ai_markers if marker in solution)

    # 检测口语化表达
    human_markers = ['其实', '你看', '就是', '不过', '可是', '说实话', '反正']
    human_count = sum(1 for marker in human_markers if marker in solution)

    # 简单评分
    if ai_count > human_count + 2:
        return format_score + (score - format_score) * 0.3
    elif human_count > ai_count:
        return format_score + (score - format_score) * 0.8
    else:
        return format_score + (score - format_score) * 0.6
