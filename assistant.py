import json,re
from functools import lru_cache
import core as c
@lru_cache(maxsize=1)
def load():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    name='Qwen/Qwen2.5-0.5B-Instruct';torch.set_num_threads(4)
    return AutoTokenizer.from_pretrained(name),AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
def generate(prompt):
    import torch
    tok,model=load();text=tok.apply_chat_template([{'role':'system','content':'Follow instructions. Return only requested output.'},{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True);x=tok(text,return_tensors='pt')
    with torch.inference_mode():out=model.generate(**x,max_new_tokens=100,do_sample=False,pad_token_id=tok.eos_token_id)
    return tok.decode(out[0,x['input_ids'].shape[1]:],skip_special_tokens=True)
def answer(question,use_llm=True):
    d=c.read();q=question.lower();branches=[str(b) for b in d.branch.unique() if str(b).lower() in q];ids=re.findall(r'\bS\d+\b',question,re.I)
    if not ids:
        ids=re.findall(r'\b(?:student\s+id|id)\s*[:=]?\s*([\w-]+)',question,re.I)
    if ids:return 'Student lookup',d[d.student_id.str.lower().isin([i.lower() for i in ids])]
    if 'student' in q or 'details' in q:
        match=d[d.student_name.fillna('').map(lambda n:bool(n) and str(n).lower() in q)]
        if len(match):return 'Student lookup',match
    if branches:d=d[d.branch.isin(branches)]
    tools={'summary':lambda:c.summary(d),'branch':lambda:c.grouped(d,'branch'),'internships':lambda:c.grouped(d,'internships'),'projects':lambda:c.grouped(d,'projects'),'skills':lambda:c.grouped(d,'skill_score'),'cgpa':lambda:c.grouped(d.assign(cgpa_band=d.cgpa.round()),'cgpa_band'),'salary':lambda:d[(d.placed==1)&(d.salary_lpa>0)].groupby('branch').salary_lpa.agg(['count','mean','min','max']).reset_index(),'pending':lambda:c.predictions(d)[[k for k in ['student_id','branch','placement_score','predicted_placed'] if k in c.predictions(d).columns]],'python':lambda:c.grouped(d,'python_skill'),'dsa':lambda:c.grouped(d,'dsa_skill'),'aptitude':lambda:c.grouped(d.assign(aptitude_band=(d.aptitude_score//10)*10),'aptitude_band')}
    intent=None
    if use_llm:
        try:
            result=generate('Choose exactly one tool name from '+', '.join(tools)+'. Question: '+question).strip().lower();intent=result if result in tools else None
        except Exception as e:c.log('LLM fallback',str(e))
    if not intent:
        intent=next((k for k in ['salary','internships','projects','cgpa','python','dsa','aptitude','skills','pending','branch'] if k in q), 'summary')
    return f'Tool: {intent} (database results; check that this matches your question)',tools[intent]()
