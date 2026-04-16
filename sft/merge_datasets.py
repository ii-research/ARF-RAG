import json

DATA_DIR = './generated_answers'
GENERATOR = 'Qwen3-4B-Instruct'
SPLIT = 'train'

# Annotated Dataset
DATASET = ['hotpotqa', '2wikimultihopqa']

q_a = []
qo_a = []
q_s = []
qo_s = []

for dataset in DATASET:
    annotated_data_dir = f"{DATA_DIR}/{dataset}/{SPLIT}_{GENERATOR}/annotated_answers"

    with open(f"{annotated_data_dir}/annotated_correct_stage1.json", "r") as f:
        q_a += [json.loads(line) for line in f] # num: 80214

    with open(f"{annotated_data_dir}/annotated_correct_stage2.json", "r") as f:
        qo_a += [json.loads(line) for line in f] # num: 24662
        
    with open(f"{annotated_data_dir}/annotated_partially_correct_stage1.json", "r") as f:
        q_s += [json.loads(line) for line in f] # num: 4727

    with open(f"{annotated_data_dir}/annotated_partially_correct_stage2.json", "r") as f:
        qo_s += [json.loads(line) for line in f]

    with open(f"{annotated_data_dir}/annotated_incorrect_stage2.json", "r") as f:
        qo_s += [json.loads(line) for line in f] # num: 19777

print("Num of 'input: question - output: [answer] generated_answer' examples: ", len(q_a))
print("Num of 'input: question, observation - output: [answer] generated_answer' examples: ", len(qo_a))
print("Num of 'input: question - output: [search] generated_query' examples: ", len(q_s))
print("Num of 'input: question, observation - output: [search] generated_query' examples: ", len(qo_s))

# merge datasets of 4 scenarios into 1 dataset, with a distribution of 20%, 25%, 30%, 25%
import random
random.seed(42)

random.shuffle(q_a)
random.shuffle(qo_a)
random.shuffle(q_s)
random.shuffle(qo_s)

partial_q_a = q_a[:3152]
partial_qo_a = qo_a[:3940]
partial_q_s = q_s
partial_qo_s = qo_s[:3940]

merged_ds = partial_q_a + partial_qo_a + partial_q_s + partial_qo_s

random.shuffle(merged_ds)

print("Total num of examples: ", len(merged_ds))

with open("./generated_answers/merged_dataset.json", "w") as f:
    for item in merged_ds:
        f.write(json.dumps(item) + "\n")


