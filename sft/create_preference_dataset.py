import argparse
import json
import os
from typing import Optional

from data_class import USER_INSTRUCT, USER_INSTRUCT_WITH_OBSERVATION, BEST_QUERIES


def get_best_query(example_id: str, stage: int) -> str:
    best_query_dict = BEST_QUERIES.get(example_id, {})
    if not best_query_dict:
        return ""
    if stage == 1:
        return best_query_dict.get("hop1_search_query", "")
    if stage == 2:
        return best_query_dict.get("hop2_search_query", "")
    return ""


def stringify_observation(observation) -> str:
    if observation is None:
        return ""
    if isinstance(observation, str):
        return observation
    if isinstance(observation, list):
        parts = []
        for item in observation:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(item["text"])
                elif "long_text" in item:
                    parts.append(item["long_text"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=True))
                continue
            parts.append(str(item))
        return "".join(parts)
    return str(observation)


def build_prompt(question: str, observation: str, stage: int) -> str:
    if stage == 1:
        return USER_INSTRUCT.format(question=question)
    return USER_INSTRUCT_WITH_OBSERVATION.format(
        question=question, observation=observation
    )


def load_results(results_path: str) -> list[dict]:
    with open(results_path, "r") as f:
        return [json.loads(line) for line in f]


def make_preference_item(item: dict, stage: int, answer_threshold: float) -> Optional[dict]:
    example_id = item.get("id")
    question = item.get("question", "")
    generated_answer = item.get("generated_answer", "")
    f1_score = item.get("f1_score", 0.0)
    best_query = get_best_query(example_id, stage)

    if not best_query or not generated_answer:
        return None

    observation = item.get("supporting_facts")
    if observation is None:
        observation = item.get("retrieved_observation")
    observation_str = stringify_observation(observation)

    prompt = build_prompt(question, observation_str, stage)
    answer_resp = f"[answer] {generated_answer}"
    search_resp = f"[search] {best_query}"

    if f1_score >= answer_threshold:
        chosen = answer_resp
        rejected = search_resp
        preference = "answer"
    else:
        chosen = search_resp
        rejected = answer_resp
        preference = "search"

    return {
        "id": example_id,
        "stage": stage,
        "question": question,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "answer_response": answer_resp,
        "search_response": search_resp,
        "generated_answer": generated_answer,
        "best_query": best_query,
        "f1_score": f1_score,
        "preference": preference,
    }


def build_leret_dataset(preference_items: list[dict]) -> dict:
    leret_data: dict = {}
    for item in preference_items:
        prompt = item["prompt"]
        if prompt not in leret_data:
            leret_data[prompt] = {"responses": [], "pairs": [], "sft_target": None}

        responses = leret_data[prompt]["responses"]

        def ensure_index(resp: str) -> int:
            if resp in responses:
                return responses.index(resp)
            responses.append(resp)
            return len(responses) - 1

        chosen_idx = ensure_index(item["chosen"])
        rejected_idx = ensure_index(item["rejected"])
        leret_data[prompt]["pairs"].append((chosen_idx, rejected_idx))

        if leret_data[prompt]["sft_target"] is None:
            leret_data[prompt]["sft_target"] = item["chosen"]
        elif item["preference"] == "answer" and leret_data[prompt]["sft_target"].startswith("[search]"):
            leret_data[prompt]["sft_target"] = item["chosen"]

    return leret_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="generated_answers")
    parser.add_argument("--dataset", type=str, default="hotpotqa")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--generator", type=str, default="Qwen3-4B-Instruct")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2])
    parser.add_argument(
        "--merge_stages",
        action="store_true",
        help="Merge stage1 and stage2 into a single preference dataset.",
    )
    parser.add_argument(
        "--answer_threshold",
        type=float,
        default=1.0,
        help="F1 score threshold for preferring direct answers.",
    )
    parser.add_argument(
        "--output_format",
        type=str,
        default="jsonl",
        choices=["jsonl", "leret"],
        help="Output format for preference data.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for preference JSONL.",
    )
    args = parser.parse_args()

    data_dir = f"{args.data_dir}/{args.dataset}/{args.split}_{args.generator}"
    output_dir = args.output_dir or f"{data_dir}/preference_dataset"
    os.makedirs(output_dir, exist_ok=True)

    preference_items = []
    skipped = 0

    stages = [1, 2] if args.merge_stages else [args.stage]
    for stage in stages:
        results_path = f"{data_dir}/results_stage{stage}.json"
        results = load_results(results_path)
        for item in results:
            pref = make_preference_item(item, stage, args.answer_threshold)
            if pref is None:
                skipped += 1
                continue
            preference_items.append(pref)

    if args.output_format == "leret":
        leret_data = build_leret_dataset(preference_items)
        if args.merge_stages:
            output_path = f"{output_dir}/preference_leret_merged.json"
        else:
            output_path = f"{output_dir}/preference_leret_stage{args.stage}.json"
        with open(output_path, "w") as f:
            json.dump(leret_data, f, ensure_ascii=True)
        print(f"Wrote {len(leret_data)} prompts to {output_path}.")
    else:
        if args.merge_stages:
            output_path = f"{output_dir}/preference_merged.jsonl"
        else:
            output_path = f"{output_dir}/preference_stage{args.stage}.jsonl"
        with open(output_path, "w") as f:
            for item in preference_items:
                f.write(json.dumps(item, ensure_ascii=True) + "\n")
        print(f"Wrote {len(preference_items)} preference pairs to {output_path}.")

    if skipped:
        print(f"Skipped {skipped} items missing best query or generated answer.")


if __name__ == "__main__":
    main()
