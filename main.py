import asyncio
import json
import logging
import os
import re
import sys
from argparse import ArgumentParser

import pandas as pd
from datasets import load_dataset
from openai import AsyncOpenAI
from tqdm import tqdm
from transformers import AutoTokenizer, set_seed

from wangchanthai_instruct.prompts import ACC_PROMPT_TEMPLATE, PROMPT_TEMPLATE

logger = logging.getLogger(__name__)


async def judge(client, response, model):
    if response["task_type"] in ["Multiple choice", "Open QA", "Classification", "Closed QA"]:
        template = ACC_PROMPT_TEMPLATE
    else:
        template = PROMPT_TEMPLATE
    try:
        completion = await client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": template.format(
                        question=response["prompt"],
                        answer=response["response"],
                        ref_answer=response["reference"],
                    ),
                },
            ],
        )
        judgement = completion.choices[0].message.content
        correct_match = re.search(r"Correctness:\s*\[\[(\d+)\]\]", judgement)
        rating_match = re.search(r"Rating:\s*\[\[(\d+)\]\]", judgement)

        rating = int(rating_match.group(1)) if rating_match else None
        correct = int(correct_match.group(1)) if correct_match else None

        return {
            "id": response["id"],
            "domain": response["domain"],
            "task_type": response["task_type"],
            "judgement": judgement,
            "rating": rating,
            "correct": correct,
            "response": response["response"],
            "reference": response["reference"],
        }
    except Exception as e:
        return {
            "id": response["id"],
            "error": str(e),
            "prompt": response["prompt"],
            "response": response["response"],
        }


async def llm_as_a_judge(responses: list[dict[str, str]], model: str, batch_size: int = 200):
    client = AsyncOpenAI()
    results = []

    for i in tqdm(range(0, len(responses), batch_size), desc="LLM as a Judge"):
        batch = responses[i : i + batch_size]
        tasks = [judge(client, response, model) for response in batch]

        batch_results = await asyncio.gather(*tasks)
        results.extend(batch_results)

    return results


def main(args):
    # Setup
    set_seed(args.seed)
    model_name = os.path.basename(args.model_name_or_path)
    os.makedirs(output_dir := os.path.join(args.output_dir, model_name), exist_ok=True)
    response_path = os.path.join(output_dir, "response.json")

    logging.basicConfig(
        level=logging.INFO,
        format="[WangchanThaiInstruct] %(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(output_dir, "log.log"), "w"),
        ],
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=True)

    def preprocess(example):
        instruction = example["Instruction"]
        if example["Input"] is not None:
            instruction += "\n\n" + example["Input"]

        message = [{"role": "user", "content": instruction}]
        return dict(
            prompt=tokenizer.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=args.thinking,
            )
        )

    dataset = load_dataset("airesearch/WangchanThaiInstruct", split="test")
    dataset = dataset.map(preprocess, batched=False, desc="Processing WangchanThaiInstruct")

    if args.resume and os.path.isfile(response_path):
        responses = json.load(open(response_path, "r"))
        ids_ran = set([r["id"] for r in responses])
        dataset = dataset.filter(lambda x: x["ID"] not in ids_ran)
        logger.info(
            f"--- Resuming inference from previous {response_path}, if this is undesirable please uncheck the resume flag ---\n"
            f"--- Number of samples: {len(dataset)} ---"
        )
    else:
        responses = []

    if len(dataset):
        from vllm import LLM, SamplingParams

        model = LLM(
            model=args.model_name_or_path,
            trust_remote_code=True,
            tensor_parallel_size=args.tensor_parallel_size,
        )
        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=args.min_p,
            max_tokens=args.max_tokens,
            stop_token_ids=[tokenizer.eos_token_id],
        )
        outputs = model.generate([data["prompt"] for data in dataset], sampling_params)

        for i, output in enumerate(outputs):
            data = dataset[i]
            responses.append(
                dict(
                    id=data["ID"],
                    prompt=output.prompt,
                    response=output.outputs[0].text,
                    domain=data["Domain"],
                    task_type=data["Task_type"],
                    reference=data["Output"],
                )
            )

        with open(response_path, "w", encoding="utf-8") as f:
            json.dump(responses, f, ensure_ascii=False, indent=4)

    # LLM as a Judge
    judgements = []
    results = asyncio.run(llm_as_a_judge(responses, args.judge_model))
    judgements += results
    judgement_df = pd.DataFrame(judgements)

    logging.info(judgement_df.groupby("task_type")["rating"].mean())
    logging.info(judgement_df.groupby("domain")["rating"].mean())

    with open(os.path.join(output_dir, "judgement.json"), "w", encoding="utf-8") as f:
        json.dump(judgements, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--judge_model", type=str, default="gpt-4o-2024-11-20")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume inference from previous run")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode for hybrid reasoning models")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=None)
    main(parser.parse_args())
