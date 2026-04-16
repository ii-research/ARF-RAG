import json
import os
import sys
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import argparse
from evaluate_f1 import get_max_f1

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from utils.data_utils import get_dataset

def get_arguments():
    parser = argparse.ArgumentParser()
     
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--peft_model_path", type=str, required=False)
    parser.add_argument("--use_lora", action="store_true", default=False)
    parser.add_argument("--data_path", type=str, required=False)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="popqa")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--generator", type=str)
    parser.add_argument("--is_debug", action="store_true", default=False)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    
    return parser.parse_args()



def main():
    args = get_arguments()
    
    base_model_path = args.base_model_path
    data_path = args.data_path
    output_dir = args.output_path
    dataset_name = args.dataset
    generator = args.generator
    use_lora = args.use_lora
    split = args.split

    
    if use_lora:
        peft_model_path = args.peft_model_path
    else:
        peft_model_path = base_model_path
    
    
    print(" ----- load model ----- ")
    model = AutoModelForCausalLM.from_pretrained(peft_model_path,  
                                                torch_dtype=torch.bfloat16, 
                                                device_map="auto", 
                                                low_cpu_mem_usage=True,
                                                )
    tokenizer = AutoTokenizer.from_pretrained(peft_model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    tokenizer.padding_side = "left"
    
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    
    output_path = f"{output_dir}/{dataset_name}/{split}_{generator}"
    
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    
    if args.stage == 2:
        if not data_path:
            raise ValueError("Must provide data manually for stage2's generation")
        else:
            with open(data_path, 'r') as f:
                src_ds = [json.loads(line) for line in f]
            
    else:
        src_ds = get_dataset(dataset_name)[split]
        
    def format_src_ds(example):
        question = example['question']
        
        if args.stage == 1:
            question_prompt = f"Answer the following question in a single word or a short phrase.\n\nQuestion: {question}\n"
        else:
            question_prompt = f"Answer the following question based on the provided observation in a single word or a short phrase.\n\nQuestion: {question}\nObservation: {''.join(example['supporting_facts'])}\n"

        messages = [
            {"role": "user", "content": question_prompt}
        ]
        
        input_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        if args.is_debug:

            print(list(example.keys()))
        
        example['answer'] = example['ground_truth_answer'] if args.stage ==2 else example['answer']

        example['prompt'] = input_prompt

        return example
    
    if args.stage == 1:
        formatted_src_ds = src_ds.map(format_src_ds)
    else:
        formatted_src_ds = [format_src_ds(example) for example in src_ds]
    
    if args.is_debug:
        formatted_src_ds = formatted_src_ds.select(range(5))
    
    print(f"example of formatted prompt : {formatted_src_ds[0]['prompt']}")
    
    batch_size = args.batch_size
    results = []

    for i in tqdm(range(0, len(formatted_src_ds), batch_size), desc="Generating results"):
        if args.stage == 1:
            batch = formatted_src_ds.select(range(i, min(i + batch_size, len(formatted_src_ds))))
        else:
            batch = formatted_src_ds[i: min(i + batch_size, len(formatted_src_ds))]
        prompts = [p['prompt'] for p in batch]
        
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)

        with torch.no_grad():
            if "Llama3" in generator:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    num_beams=4,
                    early_stopping=True,
                    do_sample=True,
                    top_p=0.9,
                    eos_token_id=tokenizer.eos_token_id,
                )
            else:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    num_beams=4,
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                    min_p=0,
                )

        generated_answers = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

        for j, p in enumerate(batch):
            answer = generated_answers[j]
            results.append({
                "id": p['id'],
                "question": p['question'],
                "ground_truth_answer": p["answer"] if isinstance(p["answer"], list) else [p["answer"]],
                'generated_answer': answer,
                "f1_score": get_max_f1(answer, p["answer"] if isinstance(p["answer"], list) else [p["answer"]]),
                "supporting_facts": p.get('paragraphs') if args.stage == 1 else p.get('supporting_facts'),
            })

            if args.is_debug:
                print(results[-1])
        
    print(f"Generation done! totally {len(results)} results generated.")

    with open(f"{output_path}/results_stage{args.stage}.json", "w") as f:
        for res in results:
            json.dump(res, f)
            f.write("\n")
    
        
    print("Over!")
    
if __name__ == "__main__":
    main()

    
    