#!/Users/kobe/miniforge3/envs/loratest/bin/python3
"""
Qwen3.5-0.8B LoRA 微调脚本
适配 Apple Silicon (MPS) / CUDA / CPU
"""

import os
import json
import argparse
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType


# ============================================================
# 配置区 - 可根据需要调整
# ============================================================
DEFAULT_CONFIG = {
    # 模型
    "model_name": "models/Qwen3.5-0.8B",  # 本地模型路径
    "max_seq_length": 512,             # 最大序列长度

    # LoRA 参数
    "lora_r": 8,                       # LoRA 秩
    "lora_alpha": 16,                  # LoRA 缩放系数
    "lora_dropout": 0.05,              # LoRA Dropout
    "target_modules": [                # 要注入 LoRA 的模块
        "q_proj", "k_proj", "v_proj",
        "o_proj", "gate_proj",
        "up_proj", "down_proj",
    ],

    # 训练参数
    "num_train_epochs": 10,             # 训练轮数
    "per_device_train_batch_size": 2,  # 每设备 batch size
    "gradient_accumulation_steps": 4,  # 梯度累积步数 (等效 batch_size = 2*4 = 8)
    "learning_rate": 2e-4,             # 学习率
    "warmup_ratio": 0.1,              # 预热比例
    "logging_steps": 5,                # 日志间隔
    "save_steps": 50,                  # 保存间隔
    "save_total_limit": 3,             # 最多保留检查点数
    "fp16": False,                     # 是否使用 fp16 (CUDA)
    "bf16": False,                     # 是否使用 bf16

    # 路径
    "train_data": "train_data.jsonl",  # 训练数据路径
    "output_dir": "output",            # 输出目录
}


def detect_device():
    """自动检测最佳计算设备"""
    if torch.cuda.is_available():
        device = "cuda"
        print(f"✅ 使用 CUDA GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = "mps"
        print("✅ 使用 Apple Silicon MPS 加速")
    else:
        device = "cpu"
        print("⚠️  使用 CPU（训练速度会较慢）")
    return device


def load_training_data(data_path):
    """加载 JSONL 格式的训练数据"""
    print(f"\n📂 加载训练数据: {data_path}")
    samples = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                samples.append(item)
            except json.JSONDecodeError as e:
                print(f"  ⚠️  第 {line_num} 行解析失败: {e}")

    print(f"  ✅ 加载了 {len(samples)} 条训练样本")
    return Dataset.from_list(samples)


def format_and_tokenize(examples, tokenizer, max_seq_length):
    """
    将 instruction/output 格式化为模型训练格式并 tokenize
    使用 ChatML 格式（Qwen 系列模型的原生格式）
    """
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    for i in range(len(examples["instruction"])):
        instruction = examples["instruction"][i]
        output = examples["output"][i]

        # 构造 ChatML 格式
        # system + user + assistant
        messages = [
            {"role": "user", "content": instruction},
        ]
        # 使用 tokenizer 的 chat template 编码 prompt 部分
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        full_text = prompt_text + output + tokenizer.eos_token

        # Tokenize 完整文本
        tokenized_full = tokenizer(
            full_text,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            return_tensors=None,
        )

        # Tokenize prompt 部分（用于计算 label mask）
        tokenized_prompt = tokenizer(
            prompt_text,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            return_tensors=None,
        )

        input_ids = tokenized_full["input_ids"]
        attention_mask = tokenized_full["attention_mask"]

        # 构造 labels：prompt 部分设为 -100（不计算 loss），只对回答部分计算 loss
        labels = [-100] * len(tokenized_prompt["input_ids"]) + \
                 input_ids[len(tokenized_prompt["input_ids"]):]

        # 确保长度一致
        labels = labels[:len(input_ids)]

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)

    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list,
    }


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-0.8B LoRA 微调")
    parser.add_argument("--model_name", type=str, default=DEFAULT_CONFIG["model_name"],
                        help="HuggingFace 模型名或本地路径")
    parser.add_argument("--train_data", type=str, default=DEFAULT_CONFIG["train_data"],
                        help="训练数据路径 (JSONL 格式)")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"],
                        help="输出目录")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["num_train_epochs"],
                        help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["per_device_train_batch_size"],
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["learning_rate"],
                        help="学习率")
    parser.add_argument("--max_seq_length", type=int, default=DEFAULT_CONFIG["max_seq_length"],
                        help="最大序列长度")
    parser.add_argument("--lora_r", type=int, default=DEFAULT_CONFIG["lora_r"],
                        help="LoRA 秩")
    args = parser.parse_args()

    print("=" * 60)
    print("🚀 Qwen3.5-0.8B LoRA 微调")
    print("=" * 60)

    # 1. 检测设备
    device = detect_device()

    # 2. 加载 Tokenizer
    print(f"\n📦 加载模型: {args.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. 加载基座模型
    model_kwargs = {
        "trust_remote_code": True,
        "dtype": torch.float32,  # MPS 上用 float32 最稳定
    }
    if device == "cuda":
        model_kwargs["dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        **model_kwargs,
    )
    model.enable_input_require_grads()  # 启用输入梯度（LoRA 需要）

    print(f"  ✅ 模型加载完成，参数量: {model.num_parameters() / 1e6:.1f}M")

    # 4. 配置 LoRA
    print(f"\n🔧 配置 LoRA (r={args.lora_r}, alpha={DEFAULT_CONFIG['lora_alpha']})")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=DEFAULT_CONFIG["lora_alpha"],
        lora_dropout=DEFAULT_CONFIG["lora_dropout"],
        target_modules=DEFAULT_CONFIG["target_modules"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    trainable_params, all_params = model.get_nb_trainable_parameters()
    print(f"  ✅ LoRA 注入完成")
    print(f"  📊 可训练参数: {trainable_params:,} / {all_params:,} "
          f"({100 * trainable_params / all_params:.2f}%)")

    # 5. 加载并处理训练数据
    dataset = load_training_data(args.train_data)

    print("\n🔄 Tokenize 训练数据...")
    tokenized_dataset = dataset.map(
        lambda examples: format_and_tokenize(examples, tokenizer, args.max_seq_length),
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    print(f"  ✅ 处理完成，共 {len(tokenized_dataset)} 条样本")

    # 6. 配置训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=DEFAULT_CONFIG["gradient_accumulation_steps"],
        learning_rate=args.lr,
        warmup_ratio=DEFAULT_CONFIG["warmup_ratio"],
        logging_steps=DEFAULT_CONFIG["logging_steps"],
        save_steps=DEFAULT_CONFIG["save_steps"],
        save_total_limit=DEFAULT_CONFIG["save_total_limit"],
        fp16=DEFAULT_CONFIG["fp16"],
        bf16=DEFAULT_CONFIG["bf16"],
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        report_to="none",           # 不使用 wandb 等
        remove_unused_columns=False,
        dataloader_pin_memory=False if device == "mps" else True,
    )

    # 7. 创建 Trainer
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # 8. 开始训练！
    print("\n" + "=" * 60)
    print("🏋️ 开始训练！")
    print(f"  📁 输出目录: {args.output_dir}")
    print(f"  🔢 训练轮数: {args.epochs}")
    print(f"  📏 Batch Size: {args.batch_size} × {DEFAULT_CONFIG['gradient_accumulation_steps']} = "
          f"{args.batch_size * DEFAULT_CONFIG['gradient_accumulation_steps']}")
    print(f"  📐 学习率: {args.lr}")
    print(f"  📏 最大序列长度: {args.max_seq_length}")
    print("=" * 60 + "\n")

    trainer.train()

    # 9. 保存 LoRA 适配器
    lora_output_dir = os.path.join(args.output_dir, "lora_adapter")
    print(f"\n💾 保存 LoRA 适配器到: {lora_output_dir}")
    model.save_pretrained(lora_output_dir)
    tokenizer.save_pretrained(lora_output_dir)
    print("  ✅ 保存完成！")

    print("\n" + "=" * 60)
    print("🎉 微调完成！")
    print(f"  📁 LoRA 适配器: {lora_output_dir}")
    print(f"  💡 使用 inference.py 进行推理测试")
    print("=" * 60)


if __name__ == "__main__":
    main()
