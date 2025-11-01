# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from verl.workers.reward_manager.abstract import AbstractRewardManager
from verl.workers.reward_manager import register
from verl.utils.reward_score import default_compute_score
from verl import DataProto
import torch
import asyncio
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, List, Optional, Union, Callable
import inspect
import threading
from concurrent.futures import ThreadPoolExecutor


@dataclass
class ScoreInput:
    """输入数据结构，用于并发处理"""
    data_source: str
    solution_str: str
    ground_truth: str
    extra_info: dict
    prompt_str: str
    response_str: str
    valid_response_length: int
    index: int  # 原始数据索引


@dataclass
class ScoreOutput:
    """输出数据结构"""
    score: Union[float, dict]
    index: int
    error: Optional[str] = None


@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source",
                 enable_concurrent=True, max_concurrency=None) -> None:
        """
        Initialize the NaiveRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
            enable_concurrent: Whether to enable concurrent processing. Defaults to False for backward compatibility.
            max_concurrency: Maximum number of concurrent requests when enable_concurrent is True. Defaults to 30.
        """
        self.tokenizer = tokenizer  # Store the tokenizer for decoding token IDs
        # the number of batches of decoded responses to print to the console
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key  # Store the key for accessing the data source
        self.enable_concurrent = enable_concurrent

        # 支持环境变量控制并发数
        import os
        if max_concurrency is None:
            max_concurrency = int(
                os.getenv("MAX_CONCURRENCY", "25"))  # 默认15，更保守
        self.max_concurrency = max_concurrency
        print(
            f"[RewardManager] 并发配置: enable_concurrent={enable_concurrent}, max_concurrency={self.max_concurrency}")

    async def _async_compute_single_score(self, score_input: ScoreInput) -> ScoreOutput:
        """异步计算单个评分"""
        try:
            # 检查compute_score函数是否是异步的
            if inspect.iscoroutinefunction(self.compute_score):
                score = await self.compute_score(
                    data_source=score_input.data_source,
                    solution_str=score_input.solution_str,
                    ground_truth=score_input.ground_truth,
                    extra_info=score_input.extra_info,
                )
            else:
                # 如果是同步函数，在线程池中执行
                loop = asyncio.get_event_loop()
                score = await loop.run_in_executor(
                    None,
                    self.compute_score,
                    score_input.data_source,
                    score_input.solution_str,
                    score_input.ground_truth,
                    score_input.extra_info
                )
            return ScoreOutput(score=score, index=score_input.index)
        except Exception as e:
            return ScoreOutput(score=0.0, index=score_input.index, error=str(e))

    async def _batch_compute_scores(self, score_inputs: List[ScoreInput]) -> List[ScoreOutput]:
        """并行处理所有评分请求，限制最大并发数量"""
        # 创建信号量来控制并发数
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def bounded_compute_score(score_input: ScoreInput):
            async with semaphore:  # 使用信号量限制并发
                return await self._async_compute_single_score(score_input)

        # 为每个输入创建任务，但并发会被信号量限制
        tasks = [bounded_compute_score(score_input)
                 for score_input in score_inputs]

        # gather确保结果顺序与输入顺序一致
        return await asyncio.gather(*tasks)

    def _process_sequential(self, data: DataProto) -> tuple[torch.Tensor, defaultdict]:
        """原始的顺序处理逻辑"""
        reward_tensor = torch.zeros_like(
            data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch["prompts"]

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum(
            )
            valid_prompt_ids = prompt_ids[-int(valid_prompt_length):]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum(
            )
            valid_response_ids = response_ids[:int(valid_response_length)]

            # decode
            prompt_str = self.tokenizer.decode(
                valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(
                valid_response_ids, skip_special_tokens=True)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            extra_info["num_turns"] = num_turns

            # 检查是否为异步函数，如果是则需要特殊处理
            if inspect.iscoroutinefunction(self.compute_score):
                # 对于异步函数，在顺序模式下使用线程池来避免事件循环冲突
                def run_async_in_thread():
                    # 在新线程中创建新的事件循环
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    try:
                        return new_loop.run_until_complete(self.compute_score(
                            data_source=data_source,
                            solution_str=response_str,
                            ground_truth=ground_truth,
                            extra_info=extra_info,
                        ))
                    finally:
                        new_loop.close()

                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(run_async_in_thread)
                    score = future.result()
            else:
                score = self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                )

            if isinstance(score, dict):
                reward = score["score"]
                # Store the information including original reward
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            reward_tensor[i, int(valid_response_length) - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(f"\n{'='*80}")
                print(f"📋 样本 #{i+1} (索引: {i}, 数据源: {data_source}) [顺序模式]")
                print(f"{'='*80}")
                print(f"🔤 [原始prompt]: {prompt_str}")
                print(f"🤖 [模型response]: {response_str}")
                print(f"✅ [标准答案]: {ground_truth}")

                # 显示评分结果
                if isinstance(score, dict):
                    print(f"📊 [评分结果] (字典格式):")
                    for key, value in score.items():
                        print(f"   - {key}: {value}")
                else:
                    print(f"📊 [评分结果]: {score}")

                print(f"{'='*80}\n")

        return reward_tensor, reward_extra_info

    def _process_concurrent(self, data: DataProto) -> tuple[torch.Tensor, defaultdict]:
        """并发处理逻辑"""
        reward_tensor = torch.zeros_like(
            data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # 准备所有输入数据
        score_inputs = []
        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum(
            )
            valid_prompt_ids = prompt_ids[-int(valid_prompt_length):]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum(
            )
            valid_response_ids = response_ids[:int(valid_response_length)]

            # decode
            prompt_str = self.tokenizer.decode(
                valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(
                valid_response_ids, skip_special_tokens=True)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            extra_info["num_turns"] = num_turns

            score_inputs.append(ScoreInput(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
                prompt_str=prompt_str,
                response_str=response_str,
                valid_response_length=valid_response_length,
                index=i
            ))

        # 并发处理所有评分请求
        def run_concurrent_in_thread():
            # 在新线程中创建新的事件循环
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(
                    self._batch_compute_scores(score_inputs)
                )
            finally:
                new_loop.close()

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(run_concurrent_in_thread)
            score_outputs = future.result()

        # 处理结果
        already_print_data_sources = {}

        for score_output in score_outputs:
            i = score_output.index
            score = score_output.score
            score_input = score_inputs[i]

            if score_output.error:
                print(
                    f"Error computing score for index {i}: {score_output.error}")
                score = 0.0

            if isinstance(score, dict):
                reward = score["score"]
                # Store the information including original reward
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            reward_tensor[i, int(
                score_input.valid_response_length) - 1] = reward

            # 调试输出逻辑 - 优化版本，显示索引和对应关系
            data_source = score_input.data_source
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(f"\n{'='*80}")
                print(f"📋 样本 #{i+1} (索引: {i}, 数据源: {data_source})")
                print(f"{'='*80}")
                print(f"🔤 [原始prompt]: {score_input.prompt_str}")
                print(f"🤖 [模型response]: {score_input.response_str}")
                print(f"✅ [标准答案]: {score_input.ground_truth}")

                # 显示评分结果
                if isinstance(score, dict):
                    print(f"📊 [评分结果] (字典格式):")
                    for key, value in score.items():
                        print(f"   - {key}: {value}")
                else:
                    print(f"📊 [评分结果]: {score}")

                # 如果有错误，显示错误信息
                if score_output.error:
                    print(f"❌ [错误信息]: {score_output.error}")

                print(f"{'='*80}\n")

        return reward_tensor, reward_extra_info

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {
                    key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        # 根据配置选择处理方式
        if self.enable_concurrent:
            reward_tensor, reward_extra_info = self._process_concurrent(data)
        else:
            reward_tensor, reward_extra_info = self._process_sequential(data)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
