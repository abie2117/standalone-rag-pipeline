import json, os
import numpy as np

class LocalVectorStore:
    """Small local demo store; use pgvector for concurrent production workloads."""
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            with open(path,"w",encoding="utf-8") as f: json.dump([],f)
    def add(self, items):
        with open(self.path,encoding="utf-8") as f: data=json.load(f)
        data.extend(items)
        with open(self.path,"w",encoding="utf-8") as f: json.dump(data,f)
    def search(self, query_vector, top_k=5):
        with open(self.path,encoding="utf-8") as f: data=json.load(f)
        q=np.asarray(query_vector,dtype=float); qn=np.linalg.norm(q)
        scored=[]
        for item in data:
            v=np.asarray(item["embedding"],dtype=float); denom=qn*np.linalg.norm(v)
            score=float(np.dot(q,v)/denom) if denom else 0.0
            scored.append({**item,"score":score})
        return sorted(scored,key=lambda x:x["score"],reverse=True)[:top_k]
