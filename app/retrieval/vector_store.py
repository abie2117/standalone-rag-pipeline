import json, os
import numpy as np

class LocalVectorStore:
    """JSON-backed development store; not intended for concurrent production writes."""
    def __init__(self,path):
        self.path=path; os.makedirs(os.path.dirname(path) or '.',exist_ok=True)
        if not os.path.exists(path):
            with open(path,'w',encoding='utf-8') as f: json.dump([],f)
    def add_documents(self,documents):
        with open(self.path,encoding='utf-8') as f: data=json.load(f)
        data.extend(documents)
        with open(self.path,'w',encoding='utf-8') as f: json.dump(data,f)
    def similarity_search(self,query_embedding,top_k=5):
        with open(self.path,encoding='utf-8') as f: data=json.load(f)
        q=np.asarray(query_embedding,dtype=float); qn=np.linalg.norm(q); scored=[]
        for doc in data:
            v=np.asarray(doc['embedding'],dtype=float); denom=qn*np.linalg.norm(v)
            score=float(np.dot(q,v)/denom) if denom else 0.0
            scored.append({**doc,'score':score})
        return sorted(scored,key=lambda x:x['score'],reverse=True)[:top_k]
