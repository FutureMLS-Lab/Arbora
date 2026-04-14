"""Evaluate per-token acceptance rate (acc_0 ~ acc_6) on a trained checkpoint.

Loads a draft model checkpoint + target model, runs forward on the training data,
and outputs per-position acceptance rate. No backward pass, no training.

Usage:
    torchrun --standalone --nproc_per_node 8 scripts/eval_per_token_acc.py \
        --target-model-path Qwen/Qwen3-4B \
        --draft-model-config ./configs/qwen3-4b-eagle3.json \
        --ckpt-dir ./outputs/qwen3-4b-eagle3-draft-demo1/epoch_4_step_35000 \
        --train-data-path ./cache/dataset/sharegpt_train.jsonl \
        --output-path ./experiments/draft-demo1/results/per_token_acc.json \
        --max-length 4096 --batch-size 2 --chat-template qwen \
        --tp-size 1 --target-model-backend sglang
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import List, Tuple

import torch
import torch.distributed as dist
from accelerate.utils import set_seed
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from tqdm import tqdm

from datasets import Dataset
from specforge import AutoDraftModelConfig, AutoEagle3DraftModel, OnlineEagle3Model
from specforge.data import build_eagle3_dataset, generate_vocab_mapping_file, prepare_dp_dataloaders
from specforge.distributed import destroy_distributed, get_dp_group, get_tp_group, init_distributed
from specforge.modeling.target import get_eagle3_target_model
from specforge.utils import (
    print_on_rank0,
    print_with_rank,
    safe_conversations_generator,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate per-token acceptance rate")
    parser.add_argument("--target-model-path", type=str, required=True)
    parser.add_argument("--draft-model-config", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, required=True, help="Checkpoint directory to evaluate")
    parser.add_argument("--train-data-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True, help="Output JSON path for results")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--chat-template", type=str, default="qwen")
    parser.add_argument("--cache-dir", type=str, default="./cache")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--target-model-backend", type=str, default="sglang")
    parser.add_argument("--ttt-length", type=int, default=7)
    parser.add_argument("--embedding-key", type=str, default="model.embed_tokens.weight")
    parser.add_argument("--build-dataset-num-proc", type=int, default=64)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--dist-timeout", type=int, default=60)
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples to evaluate (default: all)")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(0)
    init_distributed(timeout=args.dist_timeout, tp_size=args.tp_size)

    print_on_rank0(f"Evaluating checkpoint: {args.ckpt_dir}")
    print_on_rank0(f"TTT length: {args.ttt_length} (will compute acc_0 ~ acc_{args.ttt_length - 1})")

    # Build draft model from checkpoint
    draft_model_config = AutoDraftModelConfig.from_file(
        os.path.join(args.ckpt_dir, "config.json")
    )
    draft_model = AutoEagle3DraftModel.from_pretrained(
        args.ckpt_dir,
        attention_backend="flex_attention",
        torch_dtype=torch.bfloat16,
    ).cuda()
    print_with_rank("Loaded draft model")

    # Build target model (match train_eagle3.py's build_target_model logic)
    from specforge.args import SGLangBackendArgs
    if args.target_model_backend == "sglang":
        target_model_kwargs = SGLangBackendArgs().to_kwargs()
    else:
        target_model_kwargs = {}
    target_model = get_eagle3_target_model(
        pretrained_model_name_or_path=args.target_model_path,
        backend=args.target_model_backend,
        torch_dtype=torch.bfloat16,
        device="cuda",
        **target_model_kwargs,
        trust_remote_code=args.trust_remote_code,
    )
    # set aux hidden states layers (same as train_eagle3.py)
    if (
        hasattr(draft_model_config, "eagle_config")
        and draft_model_config.eagle_config is not None
        and "eagle_aux_hidden_state_layer_ids" in draft_model_config.eagle_config
    ):
        target_model.set_aux_hidden_states_layers(
            draft_model_config.eagle_config["eagle_aux_hidden_state_layer_ids"]
        )
    else:
        target_model.set_aux_hidden_states_layers()
    print_with_rank("Loaded target model")

    # Build dataloader
    dp_size = dist.get_world_size() // args.tp_size
    target_batch_size = args.tp_size * args.batch_size

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path, trust_remote_code=args.trust_remote_code)

    dataset = Dataset.from_generator(
        generator=safe_conversations_generator,
        gen_kwargs={"file_path": args.train_data_path},
    )
    if args.max_samples and args.max_samples < len(dataset):
        dataset = dataset.select(range(args.max_samples))
        print_on_rank0(f"Using {args.max_samples} samples")

    eagle3_dataset = build_eagle3_dataset(
        dataset, tokenizer, args.chat_template, args.max_length,
        num_proc=args.build_dataset_num_proc,
    )

    # Generate vocab mapping
    vocab_mapping_path = generate_vocab_mapping_file(
        dataset=eagle3_dataset,
        target_vocab_size=draft_model_config.vocab_size,
        draft_vocab_size=draft_model_config.draft_vocab_size,
        cache_dir=os.path.join(args.cache_dir, "vocab_mapping"),
    )
    draft_model.load_vocab_mapping(vocab_mapping_path)

    dataloader = prepare_dp_dataloaders(
        eagle3_dataset, target_batch_size,
        num_workers=args.dataloader_num_workers,
        shuffle=False, process_group=get_dp_group(),
    )
    print_on_rank0(f"Dataloader: {len(dataloader)} batches")

    # Build Eagle3 model (eval only)
    eagle3_model = OnlineEagle3Model(
        target_model=target_model,
        draft_model=draft_model,
        length=args.ttt_length,
        attention_backend="flex_attention",
    )
    eagle3_model = FSDP(
        eagle3_model,
        use_orig_params=True,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16),
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
        process_group=dist.group.WORLD,
    )

    # Run evaluation
    draft_model.eval()
    all_accs = [[] for _ in range(args.ttt_length)]
    all_losses = [[] for _ in range(args.ttt_length)]

    print_on_rank0("Running evaluation...")
    with torch.no_grad():
        for data in tqdm(dataloader, desc="Eval", disable=dist.get_rank() != 0):
            eagle3_data = target_model.generate_eagle3_data(
                input_ids=data["input_ids"].cuda(),
                attention_mask=data["attention_mask"].cuda(),
                loss_mask=data["loss_mask"].cuda(),
            )

            tp_size = dist.get_world_size(get_tp_group())
            tp_rank = dist.get_rank(get_tp_group())

            def shard(t):
                return t.chunk(tp_size, dim=0)[tp_rank]

            plosses, _, acces = eagle3_model(
                input_ids=shard(eagle3_data.input_ids),
                attention_mask=shard(eagle3_data.attention_mask),
                loss_mask=shard(eagle3_data.loss_mask),
                target=shard(eagle3_data.target),
                hidden_states=shard(eagle3_data.hidden_states),
                position_ids=(
                    data["position_ids"].cuda() if "position_ids" in data else None
                ),
            )

            for i in range(len(acces)):
                all_accs[i].append(acces[i].item())
                all_losses[i].append(plosses[i].item())

    # Aggregate across all processes
    results = {}
    for i in range(args.ttt_length):
        acc_tensor = torch.tensor(sum(all_accs[i]) / max(len(all_accs[i]), 1)).cuda()
        loss_tensor = torch.tensor(sum(all_losses[i]) / max(len(all_losses[i]), 1)).cuda()
        dist.all_reduce(acc_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
        results[f"acc_{i}"] = round(acc_tensor.item(), 4)
        results[f"ploss_{i}"] = round(loss_tensor.item(), 4)

    results["checkpoint"] = args.ckpt_dir
    results["num_samples"] = len(eagle3_dataset)
    results["ttt_length"] = args.ttt_length

    if dist.get_rank() == 0:
        # Print results
        print(f"\n{'='*60}")
        print(f"  Per-Token Acceptance Rate: {os.path.basename(args.ckpt_dir)}")
        print(f"  Evaluated on {results['num_samples']} samples")
        print(f"{'='*60}")
        for i in range(args.ttt_length):
            acc = results[f"acc_{i}"]
            loss = results[f"ploss_{i}"]
            bar = "█" * int(acc * 40)
            print(f"  token {i+1} (acc_{i}): {acc:.4f}  {bar}")
        print(f"{'='*60}")
        avg_acc = sum(results[f"acc_{i}"] for i in range(args.ttt_length)) / args.ttt_length
        print(f"  Average: {avg_acc:.4f}")
        print()

        # Save to JSON
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        with open(args.output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved: {args.output_path}")

    destroy_distributed()


if __name__ == "__main__":
    main()
