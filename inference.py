#!/Users/kobe/miniforge3/envs/loratest/bin/python3
"""
推理测试脚本
支持三种模式：
  1. 直接测试基座模型:    python3 inference.py --base_only
  2. 基座模型 + LoRA:     python3 inference.py
  3. 合并后的完整模型:    python3 inference.py --merge_only
"""

import os
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def detect_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_name, lora_path, device, base_only=False):
    """加载模型，可选加载 LoRA 适配器"""
    print(f"📦 加载基座模型: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.float32 if device == "mps" else torch.bfloat16,
    }
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if not base_only and lora_path and os.path.exists(lora_path):
        from peft import PeftModel
        print(f"🔗 加载 LoRA 适配器: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        print("✅ 基座模型 + LoRA 适配器加载完成！\n")
    elif not base_only and lora_path and not os.path.exists(lora_path):
        print(f"⚠️  LoRA 适配器不存在: {lora_path}，使用基座模型")
        print("✅ 基座模型加载完成！\n")
    else:
        print("✅ 基座模型加载完成（无 LoRA）\n")

    model = model.to(device)
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, prompt, device, max_new_tokens=512):
    """生成回复"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    # 只取生成的部分
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return response


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-0.8B 推理测试")
    parser.add_argument("--model_name", type=str, default="models/Qwen3.5-0.8B",
                        help="基座模型路径")
    parser.add_argument("--lora_path", type=str, default="output/lora_adapter",
                        help="LoRA 适配器路径")
    parser.add_argument("--base_only", action="store_true",
                        help="仅使用基座模型（不加载 LoRA）")
    parser.add_argument("--merge_only", action="store_true",
                        help="使用合并后的完整模型（LoRA 已融入权重）")
    parser.add_argument("--merged_model_path", type=str, default="output/merged_model",
                        help="合并后模型的路径（配合 --merge_only 使用）")
    parser.add_argument("--prompt", type=str, default=None,
                        help="单次提问（不传则进入交互模式）")
    args = parser.parse_args()

    device = detect_device()
    print(f"🖥️  使用设备: {device}\n")

    # --merge_only 模式：直接加载合并后的完整模型
    if args.merge_only:
        merged_path = args.merged_model_path
        if not os.path.exists(merged_path):
            print("=" * 60)
            print("❌ 合并后的模型不存在！")
            print(f"   路径: {merged_path}")
            print()
            print("💡 你可能还没有执行模型合并，请先按以下步骤操作：")
            print()
            print("   第 1 步：确认已完成 LoRA 微调")
            print("   python3 lora_finetune.py")
            print()
            print("   第 2 步：合并 LoRA 适配器到基座模型")
            print("   python3 merge_lora.py")
            print()
            print("   第 3 步：再用合并后的模型推理")
            print("   python3 inference.py --merge_only")
            print("=" * 60)
            return
        # 合并后的模型就是一个完整模型，当作 base_only 加载即可
        model, tokenizer = load_model(
            merged_path, lora_path=None, device=device, base_only=True
        )
        print(f"🔀 已加载合并后的完整模型: {merged_path}\n")
    else:
        model, tokenizer = load_model(
            args.model_name, args.lora_path, device, base_only=args.base_only
        )

    if args.prompt:
        # 单次推理
        print(f"💬 问: {args.prompt}")
        response = generate_response(model, tokenizer, args.prompt, device)
        print(f"🤖 答: {response}")
    else:
        # 交互模式
        print("=" * 50)
        print("💬 交互模式（输入 quit 退出）")
        print("=" * 50)

        while True:
            prompt = input("\n🧑 你: ").strip()
            if prompt.lower() in ("quit", "exit", "q"):
                print("👋 再见！")
                break
            if not prompt:
                continue

            response = generate_response(model, tokenizer, prompt, device)
            print(f"🤖 助手: {response}")


if __name__ == "__main__":
    main()
