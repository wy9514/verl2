"""
简化版多服务质量评估 - 统一OpenAI格式
Simplified multi-service quality assessment with unified OpenAI format
"""

import re
import json
import requests
import random
import time
from typing import Dict, Any, Union, List, Optional
from dataclasses import dataclass, field


@dataclass
class ServiceConfig:
    """服务配置类 - 统一OpenAI格式"""
    api_url: str
    api_key: str
    model_name: str
    timeout: int = 60
    weight: float = 1.0  # 负载均衡权重
    enabled: bool = True
    extra_params: Dict[str, Any] = field(default_factory=dict)


class MultiServiceQualityAssessment:
    """多服务质量评估类 - 统一OpenAI格式"""

    def __init__(self, service_configs: List[ServiceConfig] = None):
        """
        初始化多服务质量评估

        Args:
            service_configs: 服务配置列表，如果为None则使用环境变量配置
        """
        self.service_configs = service_configs or self._get_configs_from_env()
        self.enabled_configs = [
            config for config in self.service_configs if config.enabled]
        self.current_index = 0  # 用于轮询

    def _get_configs_from_env(self) -> List[ServiceConfig]:
        """从环境变量获取服务配置"""
        import os

        configs = []

        # 支持多个服务配置，格式：SERVICE_URL_1, SERVICE_KEY_1, SERVICE_MODEL_1
        for i in range(1, 21):  # 支持最多20个服务
            url_key = f"SERVICE_URL_{i}"
            key_key = f"SERVICE_KEY_{i}"
            model_key = f"SERVICE_MODEL_{i}"
            weight_key = f"SERVICE_WEIGHT_{i}"
            timeout_key = f"SERVICE_TIMEOUT_{i}"

            api_url = os.getenv(url_key)
            if not api_url:
                continue

            api_key = os.getenv(key_key, "EMPTY")
            model_name = os.getenv(model_key, f"default-model-{i}")
            weight = float(os.getenv(weight_key, "1.0"))
            timeout = int(os.getenv(timeout_key, "60"))

            configs.append(ServiceConfig(
                api_url=api_url,
                api_key=api_key,
                model_name=model_name,
                weight=weight,
                timeout=timeout
            ))

        # 如果没有找到任何配置，使用默认的VLLM配置（向后兼容）
        if not configs:
            vllm_url = os.getenv(
                "VLLM_API_URL", "http://localhost:6007/v1/chat/completions")
            vllm_key = os.getenv("VLLM_API_KEY", "EMPTY")
            vllm_model = os.getenv(
                "VLLM_MODEL_NAME", "/root/autodl-tmp/Qwen3-30B-A3B-Instruct-2507-FP8")

            if vllm_url:
                configs.append(ServiceConfig(
                    api_url=vllm_url,
                    api_key=vllm_key,
                    model_name=vllm_model,
                    weight=2.0
                ))

        return configs

    def call_single_service(self, config: ServiceConfig, prompt: str) -> Optional[Dict[str, Any]]:
        """调用单个服务"""
        try:
            headers = {'Content-Type': 'application/json'}
            if config.api_key and config.api_key != "EMPTY":
                headers['Authorization'] = f'Bearer {config.api_key}'

            data = {
                "model": config.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 800,
                "temperature": 0.7,
                **config.extra_params
            }

            print(f"[质量评估] 调用服务: {config.model_name}")
            print(f"[质量评估] API地址: {config.api_url}")

            response = requests.post(
                config.api_url,
                headers=headers,
                json=data,
                timeout=config.timeout
            )

            if response.status_code == 200:
                result = response.json()
                content = result['choices'][0]['message']['content']
                return self._parse_quality_response(content)
            else:
                print(f"[质量评估] 服务请求失败，状态码: {response.status_code}")
                print(f"[质量评估] 响应内容: {response.text[:200]}...")
                return None

        except Exception as e:
            print(f"[质量评估] 服务调用异常: {str(e)}")
            return None

    def _parse_quality_response(self, content: str) -> Optional[Dict[str, Any]]:
        """解析质量评估响应 - 增强版JSON解析"""
        try:
            quality_data = None

            # 方法1: 提取```json```代码块
            json_matches = re.findall(
                r'```json\s*(.*?)\s*```', content, re.DOTALL)
            for json_str in json_matches:
                try:
                    quality_data = json.loads(json_str.strip())
                    print(f"[质量评估] 成功解析JSON代码块")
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
                            print(f"[质量评估] 成功解析JSON对象")
                            break
                    except json.JSONDecodeError:
                        continue

            # 方法3: 尝试修复常见的JSON问题
            if not quality_data:
                print(f"[质量评估] 尝试修复JSON格式...")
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
                            print(f"[质量评估] 成功修复并解析JSON")
                        except json.JSONDecodeError:
                            pass

            if not quality_data:
                # 备用方案：基于关键词提取分数
                print(f"[质量评估] 尝试从响应中提取数字分数...")
                quality_data = self._extract_scores_from_text(content)

            if quality_data:
                print(f"[质量评估] 文本质量评估结果:")
                print(f"  事实忠实度: {quality_data.get('fidelity_score', 0)}")
                print(f"  文本质量: {quality_data.get('quality_score', 0)}")
                print(f"  信息完整性: {quality_data.get('completeness_score', 0)}")
                print(f"  综合分数: {quality_data.get('final_judgment_score', 0)}")

            return quality_data

        except Exception as e:
            print(f"[质量评估] 响应解析异常: {str(e)}")
            return None

    def _extract_scores_from_text(self, text: str) -> Optional[Dict[str, Any]]:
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

    def assess_quality(self, generated_text: str, comparison_text: str,
                       max_retries: int = 3, strategy: str = "round_robin") -> Optional[Dict[str, Any]]:
        """
        多服务质量评估主函数

        Args:
            generated_text: 生成的文本
            comparison_text: 对比文本
            max_retries: 最大重试次数（会尝试不同的服务）
            strategy: 服务选择策略 ('round_robin', 'weighted_random', 'first_available')
        """
        prompt = f"""请评估以下生成文本相对于原文的质量，并返回JSON格式结果。

评估标准：
1. 事实忠实度 (0-100分)：生成文本是否与原文事实一致
2. 文本质量 (0-100分)：语法、流畅度、逻辑性
3. 信息完整性 (0-100分)：是否保留了原文核心信息

原文：{comparison_text}

生成文本：{generated_text}

请返回JSON格式结果，只包含以下字段：
```json
{{
  "fidelity_score": 数字,
  "quality_score": 数字,
  "completeness_score": 数字,
  "reasoning": "简短说明",
  "final_judgment_score": 数字
}}
```"""

        print(f"[质量评估] 开始多服务质量评估...")
        print(f"[质量评估] 可用服务数量: {len(self.enabled_configs)}")
        print(f"[质量评估] 选择策略: {strategy}")
        print(f"[质量评估] 原文长度: {len(comparison_text)} 字符")
        print(f"[质量评估] 生成文本长度: {len(generated_text)} 字符")

        tried_configs = set()

        for attempt in range(max_retries):
            # 选择一个未尝试过的配置
            available_configs = [
                c for c in self.enabled_configs if id(c) not in tried_configs]
            if not available_configs:
                print(f"[质量评估] 所有服务都已尝试过，重置尝试列表")
                tried_configs.clear()
                available_configs = self.enabled_configs

            if not available_configs:
                print(f"[质量评估] 没有可用的服务配置")
                break

            # 从可用配置中选择
            if strategy == "round_robin":
                # 轮询选择
                config = available_configs[self.current_index % len(
                    available_configs)]
                self.current_index += 1
            elif strategy == "weighted_random":
                weights = [config.weight for config in available_configs]
                config = random.choices(available_configs, weights=weights)[0]
            else:  # first_available
                config = available_configs[0]

            tried_configs.add(id(config))

            print(f"[质量评估] 第{attempt + 1}次尝试，使用服务: {config.model_name}")

            result = self.call_single_service(config, prompt)
            if result:
                print(f"[质量评估] 成功获取评估结果")
                return result

            print(f"[质量评估] 第{attempt + 1}次尝试失败，准备重试...")

        print(f"[质量评估] 所有尝试都失败了")
        return None


# 全局实例
_quality_assessor = None


def get_quality_assessor() -> MultiServiceQualityAssessment:
    """获取全局质量评估实例"""
    global _quality_assessor
    if _quality_assessor is None:
        _quality_assessor = MultiServiceQualityAssessment()
    return _quality_assessor


def call_quality_assessment_api(generated_text, comparison_text):
    """
    调用多服务文本质量评估API - 兼容原有接口
    """
    assessor = get_quality_assessor()
    return assessor.assess_quality(generated_text, comparison_text)


def compute_score(solution_str, ground_truth, extra_info, method="strict", format_score=0.0, score=1.0, enable_quality_assessment=False):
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
    # 基础清理
    solution = solution_str.strip() if solution_str else ""

    # 如果输入为空，返回format_score
    if not solution:
        print(f"[奖励函数] 输入为空，返回format_score: {format_score}")
        return format_score

    try:
        # 1. 提取原始输入文本
        original_input_text = ""  # AI生成的原始文本
        if extra_info:
            print(f"[奖励函数] 调试 - extra_info前100字符: {str(extra_info)[:100]}...")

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
                    print(f"[奖励函数] extra_info字段: {list(extra_data.keys())}")
                    # 原始输入文本（AI生成的）
                    original_input_text = (
                        extra_data.get("input", "") or
                        extra_data.get("instruction", "") or
                        extra_data.get("question", "") or
                        extra_data.get("prompt", "")
                    )
                    if original_input_text:
                        print(
                            f"[奖励函数] 从extra_info提取的AI原文长度: {len(original_input_text)}")

            except Exception as e:
                print(f"[奖励函数] extra_info解析失败: {e}")

        print(
            f"[奖励函数] 原始输入文本: {original_input_text},[奖励函数] 调试模型生成的文本: {solution}")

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
                        print(f"[奖励函数] 检测到原样输出 (相似度: {similarity:.3f})，返回0分")
                        return 0.0

        # 3. 调用AI检测API - 只检测模型生成的文本是否像AI写的
        ai_detection_result = call_ai_detection_api(solution)

        # 4. 根据配置决定是否调用文本质量评估API
        comparison_text = original_input_text
        if enable_quality_assessment:
            print(f"[奖励函数] 质量评估已启用，正在调用API...")
            quality_result = call_quality_assessment_api(
                solution, comparison_text)
        else:
            print(f"[奖励函数] 质量评估已禁用，跳过质量评估API调用")
            quality_result = None

        # 5. 整合两个API的结果计算最终分数
        final_score = calculate_integrated_score(
            ai_detection_result,
            quality_result,
            format_score,
            score,
            enable_quality_assessment
        )

        return final_score

    except Exception as e:
        print(f"[奖励函数] 处理异常: {str(e)}")
        return format_score


def call_ai_detection_api(text):
    """
    调用AI检测API - 只检测生成的文本是否像AI写的
    """
    api_url = "http://127.0.0.1:6008/detect"

    print(f"[奖励函数] 正在调用AI检测API...调用内容{text[:100]}")

    try:
        response = requests.post(
            api_url,
            json={"text": text},
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            label = result.get('label', 'Unknown')
            ai_score = result.get('score', 0.5)  # AI生成概率

            print(f"[奖励函数] AI检测结果:")
            print(f"  生成文本标签: {label}")
            print(f"  AI生成概率: {ai_score:.4f}")

            return {
                'label': label,
                'ai_probability': ai_score,
                'human_probability': 1.0 - ai_score
            }
        else:
            print(f"[奖励函数] AI检测API请求失败，状态码: {response.status_code}")
            return None

    except Exception as e:
        print(f"[奖励函数] AI检测API异常: {str(e)}")
        return None


def calculate_integrated_score(ai_detection_result, quality_result, format_score, score, enable_quality_assessment=False):
    """
    整合AI检测和质量评估结果计算最终分数

    Args:
        ai_detection_result: AI检测结果
        quality_result: 质量评估结果 (如果禁用则为None)
        format_score: 格式分数
        score: 满分值
        enable_quality_assessment: 是否启用质量评估
    """
    print(f"[奖励函数] 开始整合评分...")

    # 默认分数
    ai_score_component = 0.5
    quality_score_component = 0.5

    # 1. 处理AI检测结果 - 只看生成文本的AI特征
    if ai_detection_result:
        if ai_detection_result['label'] == 'Human-written':
            ai_prob = ai_detection_result['ai_probability']
            if ai_prob <= 0.1:
                ai_score_component = 1.0  # 非常像人类写作
            elif ai_prob <= 0.3:
                ai_score_component = 0.7 + (1.0 - ai_prob) * 0.3  # 比较像人类写作
            else:
                ai_score_component = 0.4 + (1.0 - ai_prob) * 0.6  # 一般人类写作风格
        elif ai_detection_result['label'] == 'AI-generated':
            ai_prob = ai_detection_result['ai_probability']
            if ai_prob >= 0.8:
                ai_score_component = 0.0  # 明显AI生成
            elif ai_prob >= 0.6:
                ai_score_component = 0.2  # 疑似AI生成
            else:
                ai_score_component = 0.5  # 轻微AI特征

        print(
            f"[奖励函数] AI检测评分: {ai_score_component:.4f} (基于{ai_detection_result['label']}, 概率:{ai_detection_result['ai_probability']:.3f})")

    # 2. 处理质量评估结果 - 基于改写质量评估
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

        print(f"[奖励函数] 质量评估评分: {quality_score_component:.4f}")
        print(f"  - 事实忠实度: {fidelity:.3f}")
        print(f"  - 文本质量: {quality:.3f}")
        print(f"  - 信息完整性: {completeness:.3f}")
        print(f"  - 综合判断: {final_judgment:.3f}")
    else:
        if not enable_quality_assessment:
            print(f"[奖励函数] 质量评估已禁用，使用默认质量分数")
        quality_score_component = 0.5  # 质量评估禁用时的默认分数

    # 3. 综合计算最终分数
    if enable_quality_assessment:
        # AI检测权重50%，质量评估权重50%
        integrated_score = (
            ai_score_component * 0.5 +
            quality_score_component * 0.5
        )
        print(f"[奖励函数] 使用AI检测 + 质量评估模式")
    else:
        # 仅使用AI检测，权重100%
        integrated_score = ai_score_component
        print(f"[奖励函数] 使用仅AI检测模式")

    final_score = format_score + (score - format_score) * integrated_score
    final_score = max(format_score, min(score, final_score))

    print(f"\n🎯 [文本编辑评分] 最终评分详情:")
    if enable_quality_assessment:
        print(f"   🤖 AI检测分数: {ai_score_component:.4f} (权重50%)")
        print(f"   📝 质量评估分数: {quality_score_component:.4f} (权重50%)")
    else:
        print(f"   🤖 AI检测分数: {ai_score_component:.4f} (权重100%)")
        print(f"   📝 质量评估: 已禁用")
    print(f"   ⚖️ 综合分数: {integrated_score:.4f}")
    print(f"   🏆 最终得分: {final_score:.4f}")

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
