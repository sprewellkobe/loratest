#!/Users/kobe/miniforge3/envs/loratest/bin/python3
"""
将 LoRA 适配器与基座模型合并，然后导出为 GGUF 格式
合并后可以直接用 Ollama / llama.cpp 加载使用
"""

import argparse
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser(description="合并 LoRA 适配器到基座模型")
    parser.add_argument("--model_name", type=str, default="models/Qwen3.5-0.8B",
                        help="基座模型名")
    parser.add_argument("--lora_path", type=str, default="output/lora_adapter",
                        help="LoRA 适配器路径")
    parser.add_argument("--merged_output", type=str, default="output/merged_model",
                        help="合并后模型输出路径")
    args = parser.parse_args()

    print("=" * 60)
    print("🔀 合并 LoRA 适配器到基座模型")
    print("=" * 60)

    # 1. 加载基座模型
    print(f"\n📦 加载基座模型: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    # 2. 加载 LoRA 适配器
    print(f"🔗 加载 LoRA 适配器: {args.lora_path}")
    model = PeftModel.from_pretrained(model, args.lora_path)

    # 3. 合并
    print("🔀 合并权重...")
    model = model.merge_and_unload()

    # 4. 保存
    print(f"💾 保存合并后的模型: {args.merged_output}")
    os.makedirs(args.merged_output, exist_ok=True)
    model.save_pretrained(args.merged_output)
    tokenizer.save_pretrained(args.merged_output)

    print("\n✅ 合并完成！")
    print(f"📁 模型路径: {args.merged_output}")
    print("\n💡 后续步骤:")
    print("  1. 安装 llama.cpp 并使用 convert 工具转为 GGUF:")
    print(f"     python convert_hf_to_gguf.py {args.merged_output}")
    print("  2. 或创建 Ollama Modelfile 加载合并后的模型")
    print("=" * 60)


if __name__ == "__main__":
    main()
