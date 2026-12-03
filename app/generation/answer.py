from openai import OpenAI
from app.config import OPENAI_API_KEY, CHAT_MODEL

ABSTENTION="I don't have enough information in the indexed documents to answer that."
class AnswerGenerator:
    def __init__(self):
        if not OPENAI_API_KEY: raise RuntimeError('Set OPENAI_API_KEY in .env')
        self.client=OpenAI(api_key=OPENAI_API_KEY)
    def answer(self,question:str,contexts:list[dict]):
        if not contexts: return {'answer':ABSTENTION,'citations':[],'abstained':True}
        context='\n\n'.join(f"[{i+1}] Source: {x['source']}\n{x['text']}" for i,x in enumerate(contexts))
        result=self.client.chat.completions.create(model=CHAT_MODEL,temperature=0,messages=[
          {'role':'system','content':'Answer only using the supplied context. If unsupported, say you do not have enough information. Cite claims using [1], [2], etc.'},
          {'role':'user','content':f'Context:\n{context}\n\nQuestion: {question}'}])
        return {'answer':result.choices[0].message.content,'citations':[{'source':x['source'],'score':round(x['score'],4)} for x in contexts],'abstained':False}
