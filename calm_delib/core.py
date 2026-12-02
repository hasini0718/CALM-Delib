"""Core agents, accounting and multi-agent protocols."""
import re, json, time, random, hashlib
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Optional

_NUM = re.compile(r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?')
def normalize_answer(text):
    """GSM8K-style final numeric answer. Not a full symbolic MATH evaluator."""
    text = str(text)
    if '####' in text: text = text.rsplit('####', 1)[-1]
    elif 'FINAL:' in text.upper():
        final_text = re.split('FINAL:', text, flags=re.I)[-1]
        text = next((line for line in final_text.splitlines() if line.strip()), '')
    elif '\\boxed{' in text:
        m = re.findall(r'\\boxed\{([^{}]+)\}', text)
        if m: text=m[-1]
    values = _NUM.findall(text.replace('$','').replace('−','-'))
    if not values: return text.strip().lower()
    value = values[-1].replace(',','')
    try:
        if '/' in value:
            a,b=value.split('/'); return str(round(float(a)/float(b),8))
        return str(round(float(value),8))
    except (ValueError,ZeroDivisionError): return value

def correct(pred, gold):
    return normalize_answer(pred)==normalize_answer(gold)

@dataclass
class Candidate:
    answer: str
    reasoning: str
    raw_conf: float
    tokens: int

class MockBackend:
    """Offline software smoke test ONLY. Generates pseudo responses; not a benchmark."""
    name='mock-not-a-real-llm'
    def generate(self, problem, action='INITIAL', peer='', seed=0):
        r=random.Random(int(hashlib.sha256(repr((problem,action,peer,seed)).encode()).hexdigest()[:12],16))
        numbers=_NUM.findall(problem)
        guess=sum(int(float(x.replace(',',''))) for x in numbers[:2]) if 'Calculate ' in problem and '+' in problem and len(numbers)>=2 else (int(float(numbers[0].replace(',',''))) if numbers else 0)
        guess += r.choice([-2,-1,0,0,0,1,2])
        response=f'Check arithmetic. FINAL: {guess}'
        return Candidate(str(guess),response,r.uniform(.4,.95),len(response.split())+len(problem.split()))

class HFBackend:
    def __init__(self, model_name, max_new_tokens=240, temperature=.7, top_p=.9):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ImportError as e: raise RuntimeError('Install requirements-llm.txt for --backend hf') from e
        self.torch=torch
        self.name=model_name
        self.tok=AutoTokenizer.from_pretrained(model_name)
        self.model=AutoModelForCausalLM.from_pretrained(model_name, torch_dtype='auto',device_map='auto')
        self.max_new_tokens=max_new_tokens; self.temperature=temperature;self.top_p=top_p
    def generate(self,problem,action='INITIAL',peer='',seed=0):
        torch=self.torch
        torch.manual_seed(seed)
        system='Solve the math problem. End with FINAL: <number>. Also write CONFIDENCE: <a number from 0 to 1>. Never assume another agent is correct.'
        instruction={'INITIAL':'Solve independently.', 'PERSIST':'Check your solution and retain it if justified.', 'REFINE':'Find potential mistakes and revise carefully.', 'CONCEDE':'Compare your work with the peer and change only if the peer is more convincing.'}.get(action,action)
        user=f'{problem}\n{instruction}\nPeer summary: {peer[:600]}'
        msgs=[{'role':'system','content':system},{'role':'user','content':user}]
        txt=self.tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        inputs=self.tok(txt,return_tensors='pt').to(self.model.device)
        with torch.inference_mode():
            generated=self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,do_sample=self.temperature>0,temperature=max(self.temperature,1e-4),top_p=self.top_p,pad_token_id=self.tok.eos_token_id)
        out=self.tok.decode(generated[0][inputs.input_ids.shape[-1]:],skip_special_tokens=True)
        m=re.search(r'CONFIDENCE\s*:\s*(0(?:\.\d+)?|1(?:\.0+)?)',out,re.I)
        confidence=float(m.group(1)) if m else .5
        return Candidate(normalize_answer(out),out,max(.001,min(.999,confidence)),int(generated.numel()))

def consensus(candidates,calibrator=None):
    score={}
    for c in candidates:
        a=normalize_answer(c.answer)
        w=calibrator(c.raw_conf) if calibrator else c.raw_conf
        score[a]=score.get(a,0)+max(.001,w)
    return max(score,key=score.get) if score else ''

def features(candidates, spent, budget, prev_answer=None, calibrator=None, ablate='none'):
    answers = [normalize_answer(c.answer) for c in candidates]
    n = len(answers)
    d = 1 - max(Counter(answers).values()) / n
    cs = [calibrator(c.raw_conf) if calibrator else c.raw_conf for c in candidates]
    winner = consensus(candidates, calibrator)
    conf_feat = 0.5 if ablate == 'no_conf' else sum(cs) / n
    dis_feat = 0.0 if ablate == 'no_disagree' else d
    bud_feat = 1.0 if ablate == 'no_budget' else max(0., (budget - spent) / max(1, budget))
    return [conf_feat, dis_feat, float(prev_answer is not None and winner != prev_answer), bud_feat]

def agent_action(candidate, other_candidates, calibrator=None):
    peers = [c for c in other_candidates if c is not candidate]
    if not peers:
        return 'PERSIST'
    strongest = max(peers, key=lambda c: calibrator(c.raw_conf) if calibrator else c.raw_conf)
    own = calibrator(candidate.raw_conf) if calibrator else candidate.raw_conf
    peer = calibrator(strongest.raw_conf) if calibrator else strongest.raw_conf
    if normalize_answer(strongest.answer) != normalize_answer(candidate.answer) and peer > own + .12:
        return 'CONCEDE'
    return 'PERSIST' if own >= .85 and all(normalize_answer(p.answer) == normalize_answer(candidate.answer) for p in peers) else 'REFINE'

def decide(feat, mode='heuristic', policy=None, stop_confidence=.86, stop_disagreement=.01, verify_confidence=.68, verify_disagreement=.34, allow_verify=True):
    conf, d, change, remaining = feat
    if remaining <= .01:
        return 'STOP'
    if mode == 'learned':
        if policy is None:
            raise ValueError('Learned mode needs a policy checkpoint')
        act = policy.predict(feat)
        return 'CONTINUE' if (act == 'VERIFY' and not allow_verify) else act
    if d <= stop_disagreement and conf >= stop_confidence and not change:
        return 'STOP'
    if allow_verify and d >= verify_disagreement and conf >= verify_confidence:
        return 'VERIFY'
    return 'CONTINUE'

def run_item(problem, backend, mode='fixed', budget=12000, max_rounds=3, agents=3, seed=42, calibrator=None, policy=None, settings=None, ablate='none'):
    """max_rounds counts initial generation as round 1; no gold answer accessible here."""
    settings = settings or {}
    started = time.perf_counter()
    spent = 0
    verifies = 0
    history = []
    cs = []
    for i in range(agents):
        c = backend.generate(problem, seed=seed + i)
        cs.append(c)
        spent += c.tokens
    initial = consensus(cs, calibrator)
    prev = None
    allow_verify = (ablate != 'no_verify')

    def snapshot(round_number, control):
        history.append({
            'round': round_number,
            'control': control,
            'consensus': consensus(cs, calibrator),
            'features': features(cs, spent, budget, prev, calibrator, ablate=ablate),
            'tokens': spent,
            'candidates': [asdict(c) for c in cs]
        })

    for round_no in range(1, max_rounds + 1):
        f = features(cs, spent, budget, prev, calibrator, ablate=ablate)
        if mode == 'single' or agents == 1:
            action = 'STOP'
        elif mode == 'fixed':
            action = 'CONTINUE'
        else:
            decide_kwargs = {k: v for k, v in settings.items() if k in ('stop_confidence', 'stop_disagreement', 'verify_confidence', 'verify_disagreement')}
            action = decide(f, 'learned' if mode == 'learned' else 'heuristic', policy, allow_verify=allow_verify, **decide_kwargs)
        if round_no == max_rounds or spent >= budget:
            action = 'STOP'
        snapshot(round_no, action)
        if action == 'STOP':
            break
        if action == 'VERIFY':
            verifies += 1
            critique = backend.generate(problem + '\nVerify the proposed answer independently: ' + consensus(cs, calibrator), action='REFINE', seed=seed + 1000 + round_no)
            spent += critique.tokens
            if spent >= budget:
                break
            peer = critique.reasoning
        else:
            peer = '; '.join(f'answer {c.answer}, confidence {c.raw_conf:.2f}' for c in cs)
        prev = consensus(cs, calibrator)
        updated = []
        for i, c in enumerate(cs):
            meta = agent_action(c, cs, calibrator)
            if meta == 'PERSIST':
                updated.append(c)
                continue
            new = backend.generate(problem, meta, peer, seed + round_no * 100 + i)
            if spent + new.tokens > budget:
                updated.append(c)
                continue
            spent += new.tokens
            updated.append(new)
        cs = updated

    return {
        'prediction': consensus(cs, calibrator),
        'initial_prediction': initial,
        'tokens': spent,
        'rounds': len(history),
        'verify_calls': verifies,
        'latency_sec': time.perf_counter() - started,
        'confidence': max([calibrator(c.raw_conf) if calibrator else c.raw_conf for c in cs]),
        'history': history
    }