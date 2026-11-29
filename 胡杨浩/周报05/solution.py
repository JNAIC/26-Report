#progen2是一个用于预测蛋白质空间结构的模型，当然这里的solution是无法运行的，因为我把2.74GB的模型参数去掉了
#这里的solution是先导杯的赛题，所以它的代码中存在许多出题人留下的可优化的地方，但这不重要，我们现在只是学习它的实现思路与工程结构
#由于先导杯只要求优化，所以这里不包含训练，只包含前向运行的代码
"""Unified ProGen2-medium FP32 baseline for comparison.

Keep this reference file unchanged. Implement the student solution, including
any additional Python/C++/HIP source files, inside the ``submission/`` directory
and follow the public ``Solution`` interface defined in the documentation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
#
class Solution:
    """Reference FP32 dynamic-KV implementation of the competition API."""

    team_name = "starter_fp32_baseline"

    def __init__(self, model_dir: str, tokenizer_path: str, device: str = "cuda:0"):
        # Heavy initialization is intentionally done here.  The evaluator creates
        # one Solution object and does not include construction/model loading in
        # the measured generation time.
        import torch
        from tokenizers import Tokenizer
        #将训练中要用到的各种数据都放到解决方案这个类里，典型的面向对象编程思想
        self.torch = torch
        self.device = torch.device(device)
        self.tokenizer_path = Path(tokenizer_path).resolve()
        #创建一个path对象并将其转化为绝对路径
        self.model_dir = Path(model_dir).resolve()
        # 防御式编程，检查设备是否可用
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DCU/HIP is not visible through torch.cuda")

        # The official model implementation is beside tokenizer.json.  Append it
        # rather than prepending it, so a team may provide its own models/ package
        # inside the submission directory when optimizing the network code.
        asset_root = self.tokenizer_path.parent
        #sys.path是一个列表，里面存储了python查找库时从哪些文件位置查找，一般包含脚本所在目录，当前计算机的PYTHONPATH环境变量，标准库目录和第三方库目录
        # 这里将tokenizer的父目录加入到该列表中
        if str(asset_root) not in sys.path:
            sys.path.append(str(asset_root))

        from models.progen.modeling_progen import ProGenForCausalLM
        #加载tokenizer
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        #为氨基酸分配id
        token_ids = [self.tokenizer.token_to_id(letter) for letter in AMINO_ACIDS]
        #检查token是否加载成功
        if any(token_id is None for token_id in token_ids):
            raise RuntimeError("Tokenizer is missing a canonical amino-acid token")

        self.allowed_ids = torch.tensor(
            [int(token_id) for token_id in token_ids],
            dtype=torch.long,
            device=self.device,
        )
        #加载模型
        self.model = ProGenForCausalLM.from_pretrained(
            str(self.model_dir),
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        #调整模型的模式同时将其搬到DCU上
        self.model.eval().to(self.device)

    def reset(self) -> None:
        """Clear input-dependent state before one independent request.

        This baseline keeps no state between calls.  Optimized submissions may
        keep input-independent resources (compiled kernels, RoPE tables, reusable
        buffers), but must discard previous inputs, generated outputs and KV data.
        """

    @staticmethod
    def _check_prefixes(prefixes: Sequence[str]) -> list[str]:#检查前缀，sequence是之前提到的可迭代类型的父类
        #这个函数将其统一为list类型之后再输出，同时保证没有空值出现
        if not isinstance(prefixes, (list, tuple)) or not prefixes:#用isinstance检查类型
            raise ValueError("prefixes must be a non-empty list of strings")
        values = [str(prefix) for prefix in prefixes]
        if any(not value for value in values):
            raise ValueError("prefixes cannot contain an empty string")
        return values

    @property
    def metadata(self) -> dict:#导出数据方便打印的函数
        return {
            "team_name": self.team_name,
            "precision": "fp32",
            "description": "Upstream attention with dynamic KV cache",
        }
#前向过程所用函数
    def generate(self, prefixes: list[str], max_new_tokens: int) -> list[str]:
        """Generate only the new amino-acid suffix for every input prefix.

        Args:
            prefixes: Raw ProGen2 prefix strings. Batch size is ``len(prefixes)``.
            max_new_tokens: Exact number of new amino-acid letters to return.

        Returns:
            ``list[str]`` in the same order as ``prefixes``. Every string has
            exactly ``max_new_tokens`` uppercase canonical amino-acid letters.
        """

        torch = self.torch
        #因为我们进行的是一个蛋白质预测的模型，所以这里的prefixes相当于LLM的提示词
        prefixes = self._check_prefixes(prefixes)
        #最大预测数
        max_new_tokens = int(max_new_tokens)
        #检查非法参数
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        #将前缀编码为可被模型计算的形式，具体编码方式要看tokenizer的具体实现方式
        encoded = [self.tokenizer.encode(prefix).ids for prefix in prefixes]
        #同样是检查，这里出错的话，应该是tokenizer的问题
        if len({len(row) for row in encoded}) != 1:
            raise ValueError("all prefixes in one request must have equal token length")
        #将编码值转化为可被pytorch的处理的tensor类型
        input_ids = torch.tensor(encoded, dtype=torch.long, device=self.device)

        # Deterministic greedy generation restricted to the 20 canonical amino
        # acids.  This is the FP32 correctness baseline, not a speed-optimized
        # implementation.
        generated_steps: list[object] = []
        past_key_values = None
        next_input = input_ids
        # 是 PyTorch 中用于推理/评估阶段的上下文管理器
        # 作用是关闭梯度追踪并启用更激进的推理优化，从而减少内存占用、提升速度。
        # 它是 torch.no_grad() 的“升级版”，专为纯推理场景设计。
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                outputs = self.model(
                    input_ids=next_input,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                # 从模型输出中取出最后一个时间步的 logits
                # [:, -1, :] 是三维张量的切片：
                # 第一个 :：保留所有 batch 样本 → 维度 B
                # -1：取序列维度的最后一个位置 → 维度 L 中只取 1
                # 第二个 :：保留所有词表维度 → 维度 V
                # 结果形状：[B, V]，即每个样本在最后一个 token 位置上、对整个词表的未归一化分数。
                logits = outputs.logits[:, -1, :]
                # PyTorch 张量方法，沿指定维度 dim，按 index 中的下标取出对应切片。
                # [B, len(allowed_ids)]，即每个样本只保留允许的那些 token 的分数。
                restricted = logits.index_select(-1, self.allowed_ids)
                local_index = restricted.argmax(dim=-1)
                next_token = self.allowed_ids.index_select(0, local_index).unsqueeze(-1)
                generated_steps.append(next_token)
                past_key_values = outputs.past_key_values
                next_input = next_token

        generated = torch.cat(generated_steps, dim=1).detach().cpu().tolist()
        #返回输出
        return [
            "".join(self.tokenizer.id_to_token(int(token_id)) for token_id in row)
            for row in generated
        ]

