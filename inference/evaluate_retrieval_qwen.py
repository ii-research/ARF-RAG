
# from unsloth import FastModel
from argparse import ArgumentParser
from collections import Counter
from configparser import MissingSectionHeaderError
import copy
import json
import os
import re
import string
import time
import token

import numpy as np
from peft import AutoPeftModelForCausalLM, set_peft_model_state_dict
import requests
import torch
from tqdm import tqdm
from transformers import AutoTokenizer


ORIGIN_INSTRUCTION = """You will be presented with a question. If you know the answer, please respond directly. If you don't know the answer, use the provided retriever to find the necessary information and then answer the question based on your observation.

Question: {input}

Please format your output as follows:

1. If you choose to answer the question directly, please use: "[answer] YOUR_ANSWER"
2. If you choose to use the provided retriever, please use: "[search] YOUR_SEARCH_QUERY"

Please output:
"""

RETRIEVAL_INSTRUCTION = """You will be presented with a question. If you know the answer, please respond directly. If you don't know the answer, use the provided retriever to find the necessary information and then answer the question based on your observation. 

Question: {input}

Observation: {search} 

Please format your output as follows:

1. If you choose to answer the question directly, please use: "[answer] YOUR_ANSWER"
2. If you choose to use the provided retriever, please use: "[search] YOUR_SEARCH_QUERY"

Please output:
"""

ANSWER_INSTRUCTION = """You will be presented with a question and an observation of relative context. please respond directly.

Question: {input}

Observation: {search} 

Please format your output as follows:

1.please use: "[answer] YOUR_ANSWER"


Please output:
"""

def load_json(filename):
    
    with open(filename, 'r') as file:
        
        data = json.load(file)

    for i in range(len(data)):
        data[i]["answer"] = [data[i]["answer"]]

    return data

def load_jsonl(filename):
    
    data = []
    with open(filename, 'r') as file:
        for line in file:
            data.append(json.loads(line.strip()))

    return data

def save_json(data, filename):

    with open(filename, 'w') as file:
        json.dump(data, file, indent=4)

    return 

def api_search(query: str, k: int = 4):
    start_time = time.time()
    API_URL = "http://localhost:5000/retrieve"  # 检索器服务的URL
    try:
        payload = {"query": query, "k": k}
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()  # 如果状态码是4xx或5xx，则抛出异常
        data = response.json()
        docs = data.get("results", [])
        obs = " ".join([doc.get("text", "") for doc in docs])
        return obs, time.time() - start_time, docs
    except requests.exceptions.RequestException as e:
        print(f"Error calling retriever API at {API_URL}: {e}")
        return "", time.time() - start_time, []
    
def f1(decoded_preds, decoded_labels):
    f1_all = []
    for prediction, answers in zip(decoded_preds, decoded_labels):
        if type(answers) == list:
            if len(answers) == 0:
                return 0
            f1_all.append(np.max([qa_f1_score(prediction, gt)
                          for gt in answers]))
        else:
            f1_all.append(qa_f1_score(prediction, answers))
    return 100 * np.mean(f1_all)

def qa_f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def generate_response(prompt, model, tokenizer):

    model.eval()
    
    messages = [
        {"role": "user", "content": prompt},
    ]
    
    input_ids = tokenizer.apply_chat_template(
            messages, 
            tokenize=False,
            add_generation_prompt=True,
            )

    input_length = tokenizer(input_ids, return_tensors="pt").input_ids.shape[1]

    
    outputs = model.generate(
        **tokenizer(input_ids, return_tensors="pt").to(model.device),
        max_new_tokens=64,
        num_beams=4, 
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        min_p=0
    )
    
    response = outputs[0][input_length:]
    prediction = tokenizer.decode(response, skip_special_tokens=True)
    
    return prediction

def get_first_word_and_remaining(sentence):
    parts = sentence.split(maxsplit=1)
    first_word = parts[0]
    remaining_sentence = parts[1] if len(parts) > 1 else ""
    return first_word, remaining_sentence.strip()

def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def hits(ans, res, dn, dl=False):
    assert type(ans) == list, print("answer tupe is not list")
    n = 0
    res = normalize_answer(res)
    hit_ = []
    for a in ans:
        a = normalize_answer(a)
        hit_.append(res.count(a))

    for i in range(sum(hit_)):
        n += dn ** (i)
    if dl:
        n = n / len(res.split())
    print(hit_)
    print(n)
    return n

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def accuracy_list_total(preds, labels):
    match_count = 0
    for pred, label in zip(preds, labels):
        if type(label) == str:
            if exact_match_score(pred, label):
                match_count += 1
        else:
            for target in label:
                if exact_match_score(pred, target):
                    match_count += 1
                    break
    print("match_count is: ", match_count)
    print("len(preds) is: ", len(preds))
    return 100 * (match_count / len(preds))

if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate the results of retrieval LMs")
    parser.add_argument("--base_model_path", type=str, help="path to the base model path file", default="")
    parser.add_argument("--save_evaluate_path", type=str, help="path to the save path file", default="eval_res/rl/")

    parser.add_argument(
        "--checkpoint", type=str, help="trained ppo checkpoint path", default=""
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="evaluate datasets",
        default="hotpotqa",
    )
    parser.add_argument(
        "--sample_test", action="store_true", help="Whether to mini dataset to test"
    )
    parser.add_argument("--threshold", type=float, help="retrieval threshold", default=0.5)
    parser.add_argument("--max_hops", type=int, default=3, help="最大检索 hop 次数")
    parser.add_argument("--retriever_k", type=int, default=4, help="每次检索的 top-k")
    
    args = parser.parse_args()
    
    base_model_path = args.base_model_path
    print(f"Loaded model from: {base_model_path} \n")
    
    print(f"Load datasets {args.dataset} \n")
    
    args.save_evaluate_path = f"{args.save_evaluate_path}/{args.dataset}/"
    if not os.path.exists(args.save_evaluate_path):
        os.makedirs(args.save_evaluate_path)
    
    if args.dataset == "hotpotqa":
        test_data_path = "rl/datasets/tasks/hotpotqa/hotpot_dev_v1_simplified.json"
        args.save_evaluate_path += "hotpotqa_"
        test_data = load_json(test_data_path)
    elif args.dataset == '2wikimultihopqa':
        test_data_path = 'rl/datasets/tasks/2wikimultihopqa/dev_converted.jsonl'
        args.save_evaluate_path += '2wikimultihopqa_'
        test_data = load_jsonl(test_data_path)
    elif args.dataset == "popqa":
        test_data_path = "rl/datasets/tasks/popqa/test.jsonl"
        args.save_evaluate_path += "popqa_"
        test_data = load_jsonl(test_data_path)
    
    args.save_evaluate_path += 'qwen3'
        
    if args.sample_test:
        test_data = test_data[:1000]
        args.save_evaluate_path += "_sample_1000"
    
    args.save_evaluate_path += "_retrieval_threshold_"
    args.save_evaluate_path += str(args.threshold)
    
    
    print(f"Load model and tokenizer from {base_model_path}")

    model = AutoPeftModelForCausalLM.from_pretrained(
        base_model_path
    ).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    tokenizer.padding_side = "left"
    
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    
    if args.checkpoint:
        print(f"Load RL checkpoint from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=model.device, weights_only=False)
        set_peft_model_state_dict(model, checkpoint["policy_state"]["policy_model"])
        print(f"rl checkpoint loaded: {args.checkpoint} ")
        
        
    predict_list = []
    answers_list = []
    target_save_list = []
    hit_num = 0 
    no_hit_num = 0 
    infer_res_list = []
    
    for single_data in tqdm(test_data, desc="Evaluating"):
        temp_data = copy.deepcopy(single_data)
        
        infer_res = {
            "input_question_prompt": None,
            "golden_answers": None,
            "decision": [],
            "generated_query": [],
            "input_with_retrieval_prompt": [],
            "retrieval_result": [],
            "retrieval_step": 0,
            "generated_answer": None
        }
        
        answers = temp_data["answer"]
        
        question_prompt = ORIGIN_INSTRUCTION.format(input=temp_data["question"])
        
        infer_res["input_question_prompt"] = question_prompt
        infer_res["golden_answers"] = answers
        
        observation = ''
        hop = 0
        
        while hop <= args.max_hops:
            
            predicted_response = generate_response(question_prompt, model, tokenizer)
    
            print(f"Generated response: {predicted_response}")
            
            decision_tag, output = get_first_word_and_remaining(predicted_response)

            if decision_tag == "[answer]":
                predict_list.append(output)
                answers_list.append(answers)
                temp_data["predict"] = output
                
                infer_res["decision"].append(decision_tag)
                infer_res["generated_answer"] = output
                observation = ""
                break
            
            elif decision_tag == "[search]":
                try:
                    retrieved_text, search_time, docs = api_search(output, k=args.retriever_k)
                except Exception as e:
                    print(f"Retriever error: {e}")
                    retrieved_text, docs = "", []
                
                temp_data[f"Search_hop_{hop+1}"] = output
                temp_data[f"retrieve_text_hop_{hop+1}"] = retrieved_text

                infer_res["decision"].append(decision_tag)
                infer_res["generated_query"].append(output)
                infer_res["retrieval_step"] += 1 
                
                if hits(answers, retrieved_text, dn=0, dl=False) != 0:
                    hit_num += 1
                else:
                    no_hit_num += 1
                    
                observation += retrieved_text + '\n'
                
                if min(len(RETRIEVAL_INSTRUCTION.format(input=temp_data["question"], search=retrieved_text)), len(ANSWER_INSTRUCTION.format(input=temp_data["question"], search=retrieved_text))) > tokenizer.model_max_length:
                    observation = observation[:tokenizer.model_max_length - max(len(RETRIEVAL_INSTRUCTION.format(input=temp_data["question"])), len(ANSWER_INSTRUCTION.format(input=temp_data["question"])))]
                
                hop += 1
                
                if hop == args.max_hops:
                    question_prompt = ANSWER_INSTRUCTION.format(input=temp_data["question"], search=observation)
                else:    
                    question_prompt = RETRIEVAL_INSTRUCTION.format(input=temp_data["question"], search=observation)
                
                infer_res["input_with_retrieval_prompt"].append(question_prompt)
                
            else:
                print("Generation format error \n")
                temp_data["predict"] = predicted_response
                
                infer_res["decision"].append("format error")
                infer_res["generated_answer"] = predicted_response
                observation = ""
                break
            
        infer_res_list.append(infer_res)
        target_save_list.append(temp_data)
    
    print("Inference over! Computing metrics...")
    
    accuracy = round(accuracy_list_total(predict_list, answers_list), 3)

    f1_score = round(f1(predict_list, answers_list), 3)
    args.save_evaluate_path += '_'+str(accuracy)
    args.save_evaluate_path += ("_f1_" + str(f1_score) + ".json")

    print("The whole accuracy is: ", accuracy)
    print("The whole f1_score is: ", f1_score)
    print("hit_num is: ", hit_num)
    print("no_hit_num is: ", no_hit_num)

    save_json(target_save_list, args.save_evaluate_path)

    with open(f"{args.save_evaluate_path}_infer_res.json", 'w') as file:
        json.dump(infer_res_list, file, indent=4)
    
    with open(f"{args.save_evaluate_path}_eval", "w") as f:
        json.dump({
            "EM": accuracy,
            "f1": f1_score,
            "hit_num": hit_num,
            "no_hit_num": no_hit_num
        }, f)