import glob
import os
import sys

# Add the directory of this file to the path to allow absolute import of 'contriever'
# This assumes the 'contriever' library is located in a subdirectory here.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from contriever.src.contriever import load_retriever
from contriever.src.index import Indexer
from contriever.src.data import load_passages
from contriever.passage_retrieval import index_encoded_data
from contriever.src import normalize_text



class ContrieverRetriever:
    def __init__(self, model_name_or_path, passages_path, passage_embedding_glob, index_dir=None, device="cuda", fp16=True, projection_size=768, n_subquantizers=0, n_bits=8):
        self.model, self.tokenizer, _ = load_retriever(model_name_or_path)
        self.model.eval()
        self.model = self.model.to(device)
        if fp16:
            self.model = self.model.half()

        self.index = Indexer(projection_size, n_subquantizers, n_bits)
        input_paths = sorted(glob.glob(passage_embedding_glob))
        self.index_path = os.path.join(index_dir or os.path.dirname(input_paths[0]), "index.faiss")

        if os.path.exists(self.index_path):
            self.index.deserialize_from(os.path.dirname(self.index_path))
        else:
            index_encoded_data(self.index, input_paths, indexing_batch_size=1000000)
            if index_dir:
                self.index.serialize(os.path.dirname(self.index_path))

        self.passages = load_passages(passages_path)
        self.passage_id_map = {x["id"]: x for x in self.passages}

    def embed_query(self, query, lowercase=True, normalize=True, max_length=512):
        if lowercase:
            query = query.lower()
        if normalize:
            query = normalize_text.normalize(query)
        encoded = self.tokenizer.encode_plus(query, return_tensors="pt", max_length=max_length, truncation=True)
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        with torch.no_grad():
            output = self.model(**encoded)
        return output.cpu().numpy()[0]

    def embed_queries(self, queries, batch_size=64, lowercase=True, normalize=True, max_length=512):
        self.model.eval()
        embeddings, batch = [], []
        with torch.no_grad():
            for i, q in enumerate(queries):
                if lowercase:
                    q = q.lower()
                if normalize:
                    q = normalize_text.normalize(q)
                batch.append(q)
                if len(batch) == batch_size or i == len(queries) - 1:
                    encoded = self.tokenizer.batch_encode_plus(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
                    encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
                    output = self.model(**encoded)
                    embeddings.append(output.cpu())
                    batch = []
        return torch.cat(embeddings, dim=0).numpy()

    def retrieve(self, query, k=10):
        embedding = self.embed_query(query)
        top_ids, scores = self.index.search_knn(embedding, k)[0]
        return top_ids, [self.passage_id_map[pid] for pid in top_ids], scores

    def batch_retrieve(self, queries, k=10):
        embeddings = self.embed_queries(queries)
        top_k = self.index.search_knn(embeddings, k)
        results = []
        for ids, scores in top_k:
            passages = [self.passage_id_map[pid] for pid in ids]
            results.append((ids, passages, scores))
        return results

        
        
    

if __name__ == "__main__":
    retriever = ContrieverRetriever(
        model_name_or_path='facebook/contriever-msmarco',
        passages_path='/data2/fyb/wiki/psgs_w100.tsv',
        passage_embedding_glob='/data2/fyb/wiki/wikipedia_embeddings/*',
        index_dir='/data2/fyb/wiki/wiki_index',
    )
    
    dataset = load_dataset("Tevatron/wikipedia-nq", split="dev")
    
    # dataset = dataset.select(range(100)) 
    
    queries = dataset['query']
    query_ids = dataset['query_id']
    positive_passages = dataset['positive_passages']
    
    
    golden_passages = []
    results = []
    
    print("Start retrieval...")
    for query, query_id, passages in zip(queries, query_ids, positive_passages):
        passage_ids = [p['docid'] for p in passages]
        golden_passages.append(passage_ids)

        docids, docs, scores = retriever.batch_retrieve([query], k=100)[0]
        results.append({
            "qid": query_id,
            "query": query,
            "res": [
                {"docid": docid, "score": float(score), "text": doc["text"]}
                for docid, doc, score in zip(docids, docs, scores)
                ],
            "golden_passage_ids": golden_passages,
            "golden_passages": passages,
        })
        
    
    # logging.info("Saving retrieval results to JSONL...")
    print("Retrival Completed ! save results ...")
    output_path = "contriever_nq_retrieval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
       json.dump(results, f)
    
    
    
