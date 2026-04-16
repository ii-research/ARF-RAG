import random
from rl4lms.data_pools.text_generation_pool import TextGenPool, Sample
from rl4lms.data_pools.task_utils.totto import preprocess_utils
from datasets import load_dataset
from tqdm import tqdm
from nltk.tokenize import word_tokenize
import os
from urllib.request import urlretrieve
from pathlib import Path
import pandas
from collections import defaultdict
import zipfile
import json


class Ambig(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_prefix: str = "", ifdebug: bool = False):
        split_ = split
        split = Ambig.gen_split_name(split_)
        infile = f'/mnt/workspace/user/gaojingsheng/LLM/retrieval/RAG-query-rewriting/datasets/tasks/ambignq/{split}.jsonl'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        if split_ == "val":
            lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]
        if type(lines[0]['answer']) == str: #  answer -> list type
            for l in lines:
                l['answer'] = [l['answer']]
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"],
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "dev"
        else:
            raise NotImplementedError
        return split_name

class naq(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):

        split_ = split
        split = popqa.gen_split_name(split_)
        infile = f'RL4LMs/datasets/tasks/naq/{split}.json'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        # if split_ == "val":
        #     lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]

        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class three(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):

        split_ = split
        split = popqa.gen_split_name(split_)
        # if split == "train":
        #     split = "train_retrieval"
        infile = f'rl/datasets/tasks/three/{split}.json'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))

        if ifdebug:
            lines = lines[:10]

        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []

        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

def options2choices(options):
    choices = ""
    for item in options:
        
        choices += item
        choices += ": "
        choices += options[item]
        choices += " "
    return "\n\n" + choices
    
class SelectionThree(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):

        split_ = split
        split = popqa.gen_split_name(split_)

        infile = f'RL4LMs/datasets/tasks/SelectionThree/{split}.json'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))

        if ifdebug:
            lines = lines[:10]

        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []

        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"] + options2choices(item["option"]) + prompt_suffix,
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class HotpotQA(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):
        print("prepare hotpotqa datasets. ")
        if split == 'val':
            split = 'validation'
        infile = f"rl/datasets/tasks/hotpotqa_v2/{split}.jsonl"
        lines = open(infile, 'r', encoding='utf8').readlines()
        lines = [json.loads(l) for l in lines]
        if ifdebug:
            lines = lines[:10]
        
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{item['id']}",
                        prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                        references=[[item["answer"]]] if type(item["answer"]) == str else [item["answer"]],
                        meta_data=item['context'],
                        )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

class MuSiQue(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):
        print("\n--- prepare musisque datasets. ---\n")
        if split == 'val':
            split = 'dev'
        infile = f"rl/datasets/tasks/musique/{split}_converted.jsonl"
        lines = open(infile, 'r', encoding='utf8').readlines()
        lines = [json.loads(l) for l in lines]
        if ifdebug:
            lines = lines[:10]
        
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{item['id']}",
                        prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                        references=[[item["answer"]]] if type(item["answer"]) == str else [item["answer"]],
                        meta_data=item['context'],
                        )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

class WikiMultihopQA(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):
        print("\n--- prepare 2wikimultihopqa datasets. ---\n")
        if split == 'val':
            split = 'dev'
        infile = f"rl/datasets/tasks/2wikimultihopqa/{split}_converted.jsonl"
        lines = open(infile, 'r', encoding='utf8').readlines()
        lines = [json.loads(l) for l in lines]
        if ifdebug:
            lines = lines[:10]
        
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{item['id']}",
                        prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                        references=[[item["answer"]]] if type(item["answer"]) == str else [item["answer"]],
                        meta_data=item['context'],
                        )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance
    
class AllMultiHop(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):
        print("\n--- prepare all datasets. ---\n")
        if split == 'val':
            split = 'dev'
        infile1 = f"rl/datasets/tasks/2wikimultihopqa/{split}.jsonl"
        infile2 = f"rl/datasets/tasks/hotpotqa_v2/{split}.jsonl"
        lines1 = open(infile1, 'r', encoding='utf8').readlines()
        lines1 = [json.loads(l) for l in lines1]
        lines2 = open(infile2, 'r', encoding='utf8').readlines()
        lines2 = [json.loads(l) for l in lines2]
        
        
        lines = []
        for l in lines1 + lines2:
            is_2wiki = "metadata" in l

            if is_2wiki:
                # 2Wiki
                l["answer"] = l.get("golden_answers", l.get("answer"))
                if "golden_answers" in l:
                    del l["golden_answers"]

                l["supporting_facts"] = l["metadata"]["supporting_facts"]
                l["context"] = l["metadata"]["context"]

                # content -> sentences
                if "content" in l["context"] and "sentences" not in l["context"]:
                    l["context"]["sentences"] = l["context"]["content"]
                if "content" in l["context"]:
                    del l["context"]["content"]

                del l["metadata"]

            else:
                # Hotpot (already normalized)
                l["answer"] = l.get("answer")
                l["supporting_facts"] = l.get("supporting_facts")
                l["context"] = l.get("context")

                # hotpot has context["sentences"] already; do NOT touch "content"

            lines.append(l)
        
        # lines = lines1 + lines2
        random.shuffle(lines)
        if ifdebug:
            lines = lines[:10]
        
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            if isinstance(item["answer"], list):
                references = item["answer"]
            else:
                references = [item["answer"]]
            sample = Sample(id=f"{item['id']}",
                        prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                        references=references,
                        meta_data={
                            "context": item['context'],
                            "supporting_facts": item['supporting_facts']
                        },
                        )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance
    
class ambignq(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):

        split_ = split
        split = popqa.gen_split_name(split_)
        infile = f'rl/datasets/tasks/ambignq/{split}.jsonl'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        # if split_ == "val":
        #     lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]

        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class popqa(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):

        split_ = split
        split = popqa.gen_split_name(split_)
        infile = f'rl/datasets/tasks/popqa/{split}.jsonl'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        # if split_ == "val":
        #     lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]

        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class triviaqa(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):

        split_ = split
        split = popqa.gen_split_name(split_)
        infile = f'RL4LMs/datasets/tasks/triviaqa/{split}.json'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        # if split_ == "val":
        #     lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]

        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class moviedata(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_suffix: str = "", prompt_prefix: str = "", ifdebug: bool = False):

        split_ = split
        split = popqa.gen_split_name(split_)
        infile = f'RL4LMs/datasets/tasks/moviedata/{split}.json'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))

        if ifdebug:
            lines = lines[:10]

        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"] + prompt_suffix,
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class mmlusocial(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_prefix: str = "", ifdebug: bool = False):
        split_ = split
        split = mmlusocial.gen_split_name(split_)
        infile = f'/mnt/workspace/user/gaojingsheng/LLM/retrieval/RAG-query-rewriting/datasets/tasks/mmlu/test/mysplit/socialsciences-{split}-add.jsonl'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        # lines = lines[:10000]
        # if split_ == "val":
        #     lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]
        if type(lines[0]['answer']) == str: #  answer -> list type
            for l in lines:
                l['answer'] = [l['answer']]
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"],
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class mmluhumanities(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_prefix: str = "", ifdebug: bool = False):
        split_ = split
        split = mmluhumanities.gen_split_name(split_)
        infile = f'/mnt/workspace/user/gaojingsheng/LLM/retrieval/RAG-query-rewriting/datasets/tasks/mmlu/test/mysplit/humanities-{split}-add.jsonl'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        # lines = lines[:10000]
        # if split_ == "val":
        #     lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]
        if type(lines[0]['answer']) == str: #  answer -> list type
            for l in lines:
                l['answer'] = [l['answer']]
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"],
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class mmluother(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_prefix: str = "", ifdebug: bool = False):
        split_ = split
        split = mmluother.gen_split_name(split_)
        infile = f'/mnt/workspace/user/gaojingsheng/LLM/retrieval/RAG-query-rewriting/datasets/tasks/mmlu/test/mysplit/other-{split}-add.jsonl'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        # lines = lines[:10000]
        # if split_ == "val":
        #     lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]
        if type(lines[0]['answer']) == str: #  answer -> list type
            for l in lines:
                l['answer'] = [l['answer']]
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"],
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

class mmlustem(TextGenPool):
    @classmethod
    def prepare(cls, split: str, prompt_prefix: str = "", ifdebug: bool = False):
        split_ = split
        split = mmlustem.gen_split_name(split_)
        infile = f'/mnt/workspace/user/gaojingsheng/LLM/retrieval/RAG-query-rewriting/datasets/tasks/mmlu/test/mysplit/stem-{split}-add.jsonl'
        if infile.split(".")[-1] == 'jsonl':
            lines = open(infile, 'r', encoding='utf8').readlines()
            lines = [json.loads(l) for l in lines] 
        elif infile.split(".")[-1] == 'json':
            lines = json.load(open(infile, 'r', encoding='utf8'))
        # lines = lines[:10000]
        # if split_ == "val":
        #     lines = lines[:1000]
        if ifdebug:
            lines = lines[:10]
        if type(lines[0]['answer']) == str: #  answer -> list type
            for l in lines:
                l['answer'] = [l['answer']]
        print(f"load {str(len(lines))} {split} examples.")
        print('eg: ', lines[0])
        samples = []
        for ix, item in enumerate(lines):
            sample = Sample(id=f"{split}_{ix}",
                           prompt_or_input_text=prompt_prefix + item["question"],
                           references=[item["answer"]]
                           )
            samples.append(sample)
        print(f"sample {str(len(lines))} {split} examples.")
        pool_instance = cls(samples)
        return pool_instance

    @staticmethod
    def gen_split_name(split: str):
        if split == "train":
            split_name = "train"
        elif split == "test" or "val":
            split_name = "test"
        else:
            raise NotImplementedError
        return split_name

def download_file_using_url(url: str, dest_path: str):
    urlretrieve(url, dest_path)

class DailyDialog(TextGenPool):
    EOU_TOKEN = "<EOU>"
    @classmethod
    def prepare(cls, split: str, context_size: int):
        split = CommonGen.gen_split_name(split)
        dataset = load_dataset("daily_dialog", split=split)
        samples = []
        utterance_id = 0
        for item in dataset:
            contexts = []
            for utterance, emotion, intent in zip(item["dialog"],
                                                  item["emotion"],
                                                  item["act"]):
                if len(contexts) >= context_size:
                    context = DailyDialog.EOU_TOKEN.join(contexts[-context_size:]) 
                    context += " " + DailyDialog.EOU_TOKEN
                    target = utterance + DailyDialog.EOU_TOKEN
                    sample = Sample(id=utterance_id, 
                                    prompt_or_input_text=context, 
                                    references=[target],
                                    meta_data={
                                        "emotion": [emotion],
                                        "intent": [intent]
                                    })
                    samples.append(sample)
                contexts.append(utterance)
                utterance_id += 1

        dp_instance = cls(samples)
        return dp_instance
