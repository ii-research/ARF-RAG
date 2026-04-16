import argparse
import os
import json

from dataclasses import asdict
from data_class import USER_INSTRUCT, USER_INSTRUCT_WITH_OBSERVATION, GeneratedAnswerData, BEST_QUERIES

import tqdm


def get_best_query(id:str, question: str, stage: int) -> str:
    best_query = ""
    best_query_dict = BEST_QUERIES.get(id, {})
    if best_query_dict:
        if stage == 1:
            best_query = best_query_dict.get("hop1_search_query", "")
        elif stage == 2:
            best_query = best_query_dict.get("hop2_search_query", "")
    return best_query    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="generated_answers")
    parser.add_argument("--dataset", type=str, default="hotpotqa")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--generator", type=str, default="Qwen3-4B-Instruct")
    parser.add_argument("--stage", type=int, default=1)
    args = parser.parse_args()
    
    data_dir = f"{args.data_dir}/{args.dataset}/{args.split}_{args.generator}"
    output_dir = f"{data_dir}/annotated_answers"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with open(f"{data_dir}/results_stage{args.stage}.json", "r") as f:
        results = [GeneratedAnswerData(**json.loads(line)) for line in f]
    
    annotated_correct_data:list[dict] = []
    annotated_incorrect_data:list[dict] = []
    annotated_partially_correct_data:list[dict] = []
    
    for item in tqdm.tqdm(results, desc="Annotating results"):
        if item.f1_score == 1.0:
            if args.stage == 1:
            # input: question - output: [answer] generated_answer
                
                prompt = {
                    "user": USER_INSTRUCT.format(question=item.question),
                    "assistant": f"[answer] {item.generated_answer}"
                }
            else:
                # input: question, observation - output: [answer] generated_answer
                prompt = {
                    "user": USER_INSTRUCT_WITH_OBSERVATION.format(question=item.question, observation="".join(item.supporting_facts)),
                    "assistant": f"[answer] {item.generated_answer}"
                }
            annotated_correct_data.append({
                "id": item.id,
                "original_question": item.question,
                "generated_query": "",
                "generated_answer": item.generated_answer,
                "ground_truth_answer": item.ground_truth_answer,
                "prompt": prompt
            })
        elif item.f1_score >= 0.2 and item.f1_score < 1.0:

            generated_query = get_best_query(item.id, item.question, args.stage)
            if generated_query == "":
                continue

            if args.stage == 1:
                # input: question - output: [search] generated_query
                prompt = {
                    "user": USER_INSTRUCT.format(question=item.question),
                    "assistant": f"[search] {generated_query}"
                }
            else:
                # input: question, observation - output: [search] generated_query
                prompt = {
                    "user": USER_INSTRUCT_WITH_OBSERVATION.format(question=item.question, observation="".join(item.supporting_facts)),
                    "assistant": f"[search] {generated_query}"
                }

            annotated_partially_correct_data.append({
                "id": item.id,
                "original_question": item.question,
                "generated_query": generated_query,
                "generated_answer": item.generated_answer,
                "ground_truth_answer": item.ground_truth_answer,
                "prompt": prompt
            })
        else:
            if args.stage == 1:
                # need for second-round of annotation   
                generated_query = get_best_query(item.id, item.question, args.stage)
                if generated_query == "":
                    continue
                
                annotated_incorrect_data.append({
                    **asdict(item),
                    "generated_query": generated_query,
                })
            else:
                # input: question, observation - output: [search] generated_query
                generated_query = get_best_query(item.id, item.question, args.stage)
                
                if generated_query == "":
                    continue
            
                
                prompt = {
                    "user": USER_INSTRUCT_WITH_OBSERVATION.format(question=item.question, observation="".join(item.supporting_facts)),
                    "assistant": f"[search] {generated_query}"
                }   
                annotated_incorrect_data.append({
                    "id": item.id,
                    "original_question": item.question,
                    "generated_query": generated_query,
                    "generated_answer": item.generated_answer,
                    "ground_truth_answer": item.ground_truth_answer,
                    "prompt": prompt
                })
    
    print(f"Annotated correct data size: {len(annotated_correct_data)}")
    print(f"Annotated partially correct data size: {len(annotated_partially_correct_data)}")
    print(f"Annotated incorrect data size: {len(annotated_incorrect_data)}")
    

    with open(f"{output_dir}/annotated_correct_stage{args.stage}.json", "w") as f:
        for item in annotated_correct_data:
            f.write(json.dumps(item) + "\n")
    
    with open(f"{output_dir}/annotated_partially_correct_stage{args.stage}.json", "w") as f:
        for item in annotated_partially_correct_data:
            f.write(json.dumps(item) + "\n")
    
    with open(f"{output_dir}/annotated_incorrect_stage{args.stage}.json", "w") as f:
        for item in annotated_incorrect_data:
            f.write(json.dumps(item) + "\n")
    

if __name__ == "__main__":
    main()