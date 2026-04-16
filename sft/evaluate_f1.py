import argparse
import json
import re
import string
from collections import Counter

def normalize_answer(s: str) -> str:
    """
    Lower text and remove punctuation, articles and extra whitespace.
    """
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

def f1_score(prediction: str, ground_truth: str) -> float:
    """Computes F1 score between a prediction and a single ground truth."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()

    if not prediction_tokens or not ground_truth_tokens:
        return 0.0

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def get_max_f1(prediction: str, ground_truths: list) -> float:
    """Computes max F1 score over a list of ground truths."""
    if not ground_truths:
        return 0.0
    return max(f1_score(prediction, gt) for gt in ground_truths)

def evaluate_f1(input_dir: str, output_dir: str):
    """
    Reads a JSONL file, computes F1 score for each entry, and writes the
    updated entries to a new JSONL file.
    """
    evaluated_results = []

    correctly_answered_results = []
    
    partially_answered_results = []
    
    incorrectly_answered_results = []

    
    with open(f"{input_dir}/results.json", 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: Skipping malformed JSON line: {line.strip()}")
                continue

            generated_answer = data.get('generated_answer', '')
            ground_truth_answers = data.get('ground_truth_answer', [])

            f1 = get_max_f1(generated_answer, ground_truth_answers)
            
            item = {
                "id": data.get("id"),
                "question": data.get("question"),
                "generated_answer": generated_answer,
                "ground_truth_answers": ground_truth_answers,
                "f1_score": f1
            }

            evaluated_results.append(item)

            if f1 == 1.0:
                correctly_answered_results.append(item)
            elif f1 > 0.2:
                partially_answered_results.append(item)
            else:
                incorrectly_answered_results.append(item)


    with open(f"{output_dir}/results_with_f1.json", 'w') as f:
        json.dump(evaluated_results, f, indent=4)


    print(f"F1 scores calculated and saved to {output_dir}/results_with_f1.json")
    print(f"Processed {len(evaluated_results)} data points.")

def main():
    parser = argparse.ArgumentParser(description="Compute F1 score for generated answers.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="generated_answers",
        help="Path to the input JSONL file."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Path to save the output JSONL file with F1 scores.",
        required=False
    )
    args = parser.parse_args()

    args.output_dir = args.input_dir

    evaluate_f1(args.input_dir, args.output_dir)

if __name__ == '__main__':
    main()