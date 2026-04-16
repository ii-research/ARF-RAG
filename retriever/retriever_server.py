from flask import Flask, request, jsonify
from contriever_retriever import ContrieverRetriever
import numpy as np
import os

# --- Configuration ---
# 这些路径应该与你的环境配置保持一致
MODEL_NAME = 'facebook/contriever-msmarco'
PASSAGES_PATH = '/data2/fyb/wiki/psgs_w100.tsv'
EMBEDDING_GLOB = '/data2/fyb/wiki/wikipedia_embeddings/*'
INDEX_DIR = '/data2/fyb/wiki/wiki_index'

# --- 全局检索器实例 ---
# 这个实例只在服务器启动时加载一次，这是节省内存的关键
print("Loading ContrieverRetriever... This may take a while.")
retriever = ContrieverRetriever(
    model_name_or_path=MODEL_NAME,
    passages_path=PASSAGES_PATH,
    passage_embedding_glob=EMBEDDING_GLOB,
    index_dir=INDEX_DIR,
)
print("Retriever loaded successfully.")

app = Flask(__name__)

@app.route('/retrieve', methods=['POST'])
def retrieve():
    data = request.get_json()
    if not data or 'query' not in data:
        return jsonify({"error": "Missing 'query' in request body"}), 400

    query = data['query']
    k = data.get('k', 4)  # 如果请求中没有提供k，则默认为4

    try:
        # 为了保持一致性，即使是单个查询也使用batch_retrieve方法
        top_ids, docs, scores = retriever.batch_retrieve([query], k=k)[0]

        # 准备响应数据
        results = [
            {"id": doc_id, "text": doc.get("text", ""), "score": float(score)}
            for doc_id, doc, score in zip(top_ids, docs, scores)
        ]
        return jsonify({"results": results})
    except Exception as e:
        print(f"Error during retrieval: {e}")
        return jsonify({"error": "An internal error occurred during retrieval."}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)