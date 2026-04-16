from dataclasses import dataclass
import json


USER_INSTRUCT = """You will be presented with a question. If you know the answer, please respond directly. If you don't know the answer, use the provided retriever to find the necessary information and then answer the question based on your observation.
                    
                    Question: {question}
                    
                    Please format your output as follows:
                    
                    1. If you choose to answer the question directly, please use: \"[answer] YOUR_ANSWER\"
                    2. If you choose to use the provided retriever, please use: \"[search] YOUR_SEARCH_QUERY\"
                    
                    Please output:
                    """

USER_INSTRUCT_WITH_OBSERVATION = """You will be presented with a question. If you know the answer, please respond directly. If you don't know the answer, use the provided retriever to find the necessary information and then answer the question based on your observation.

                                    Question: {question}
                                    
                                    Observation: {observation}
                                    
                                    Please format your output as follows:
                                    
                                    1. If you choose to answer the question directly, please use: \"[answer] YOUR_ANSWER\"
                                    2. If you choose to use the provided retriever, please use: \"[search] YOUR_SEARCH_QUERY\"
                                    
                                    Please output:
                                    """
            



@dataclass
class GeneratedAnswerData:
    id: str
    question: str
    ground_truth_answer: str
    generated_answer: str
    supporting_facts: list[str]
    f1_score: float
    
BEST_QUERIES_FILE = "generated_answers/combined_cleaned_datasets.jsonl"
BEST_QUERIES = {}

with open(BEST_QUERIES_FILE, "r") as f:
    for line in f:
        item = json.loads(line)
        BEST_QUERIES[item["example_id"]] = {
            "question": item["question"],
            "hop1_search_query": item["hop1_search_query"],
            "hop2_search_query": item["hop2_search_query"]
        }
