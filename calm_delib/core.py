"""Core agents, accounting, counterfactual step rollout, and multi-agent protocols."""
import re, time, random, hashlib
from collections import Counter
from dataclasses import dataclass, asdict
from .data import extract_boxed

_NUM = re.compile(r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?')
_FRAC = re.compile(r'^\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}$')

def _clean_latex(s):
    s = str(s).strip().replace('$', '').replace('−', '-').replace('–', '-')
    s = re.sub(r'\\(?:left|right|displaystyle|textstyle)', '', s)
    s = re.sub(r'\\(?:text|mathrm|mathbf|mathit)\{([^{}]*)\}', r'\1', s)
    s = s.replace('\\,', '').replace('\\!', '').replace('\\ ', '').strip()
    if s.endswith('.'):
        s = s[:-1].strip()
    return s

def normalize_answer(text):
    """Normalize GSM8K numeric and MATH symbolic/LaTeX answers."""
    text = str(text)
    if '####' in text:
        text = text.rsplit('####', 1)[-1]
    elif 'FINAL:' in text.upper():
        _after = re.split('FINAL:', text, flags=re.I)[-1].strip(); text = _after.splitlines()[0] if _after else ''
    elif '\\boxed{' in text:
        text = extract_boxed(text)
    cleaned = _clean_latex(text)
    sign = -1.0 if cleaned.startswith('-') else 1.0
    body = cleaned[1:].strip() if cleaned.startswith(('-', '+')) else cleaned
    m_frac = _FRAC.match(body)
    if m_frac:
        try:
            num = float(m_frac.group(1).replace(',', ''))
            den = float(m_frac.group(2).replace(',', ''))
            if den != 0:
                return str(round(sign * num / den, 8))
        except ValueError:
            pass
    if re.fullmatch(r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?', cleaned.replace(' ', '')):
        value = cleaned.replace(' ', '').replace(',', '')
        try:
            if '/' in value:
                a, b = value.split('/')
                return str(round(float(a) / float(b), 8))
            return str(round(float(value), 8))
        except (ValueError, ZeroDivisionError):
            return value
    if re.search(r'[a-zA-Z\\]', cleaned):
        return re.sub(r'\s+', '', cleaned).lower()
    values = _NUM.findall(cleaned)
    if not values:
        return re.sub(r'\s+', '', cleaned).lower()
    value = values[-1].replace(',', '')
    try:
        if '/' in value:
            a, b = value.split('/')
            return str(round(float(a) / float(b), 8))
        return str(round(float(value), 8))
    except (ValueError, ZeroDivisionError):
        return value

def correct(pred, gold):
    return normalize_answer(pred) == normalize_answer(gold)

@dataclass
class Candidate:
    answer: str
    reasoning: str
    raw_conf: float
    tokens: int

class MockBackend:
    """Offline software smoke test ONLY. Generates pseudo responses; not a benchmark."""
    name = 'mock-not-a-real-llm'
    def generate(self, problem, action='INITIAL', peer='', seed=0):
        r = random.Random(int(hashlib.sha256(repr((problem, action, peer, seed)).encode()).hexdigest()[:12], 16))
        numbers = _NUM.findall(problem)
        base = sum(int(float(x.replace(',', ''))) for x in numbers[:2]) if 'Calculate ' in problem and '+' in problem and len(numbers) >= 2 else (int(float(numbers[0].replace(',', ''))) if numbers else 0)
        jitter = r.choice([-1, 0, 0, 0, 0, 1]) if action in ('REFINE', 'CONCEDE') else r.choice([-2, -1, 0, 0, 1, 2])
        guess = base + jitter
        conf = r.uniform(.65, .95) if jitter == 0 else r.uniform(.35, .75)
        response = f'Check arithmetic. FINAL: {guess}'
        return Candidate(str(guess), response, conf, len(response.split()) + len(problem.split()))

class HFBackend:
    def __init__(self, model_name, max_new_tokens=240, temperature=.7, top_p=.9):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ImportError as e:
            raise RuntimeError('Install requirements-llm.txt for --backend hf') from e
        self.torch = torch
        self.name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype='auto', device_map='auto')
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    def generate(self, problem, action='INITIAL', peer='', seed=0):
        torch = self.torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        system = (
            'Solve the math problem step by step. '
            'End with FINAL: <final_answer> (use \\boxed{...} for symbolic expressions). '
            'Also write CONFIDENCE: <a number from 0 to 1>. Never assume another agent is correct.'
        )
        instruction = {
            'INITIAL': 'Solve independently.',
            'PERSIST': 'Check your solution and retain it if justified.',
            'REFINE': 'Find potential mistakes and revise carefully.',
            'CONCEDE': 'Compare your work with the peer and change only if the peer is more convincing.'
        }.get(action, action)
        user = f'{problem}\n{instruction}' + (f'\nPeer summary: {peer[:600]}' if peer else '')
        msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
        txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(txt, return_tensors='pt').to(self.model.device)
        prompt_len = int(inputs.input_ids.shape[-1])
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 1e-4),
                top_p=self.top_p,
                pad_token_id=self.tok.pad_token_id,
            )
        completion_ids = generated[0][prompt_len:]
        out = self.tok.decode(completion_ids, skip_special_tokens=True)
        m = re.search(r'CONFIDENCE\s*:\s*(0(?:\.\d+)?|1(?:\.0+)?)', out, re.I)
        confidence = float(m.group(1)) if m else .5
        return Candidate(normalize_answer(out), out, max(.001, min(.999, confidence)), int(completion_ids.numel()))

def consensus(candidates, calibrator=None):
    score = {}
    for c in candidates:
        a = normalize_answer(c.answer)
        w = calibrator(c.raw_conf) if calibrator else c.raw_conf
        score[a] = score.get(a, 0) + max(.001, w)
    return max(score, key=score.get) if score else ''

def consensus_confidence(candidates, calibrator=None):
    """Mean calibrated confidence among agents supporting the winning consensus answer."""
    if not candidates:
        return 0.5
    winner = consensus(candidates, calibrator)
    supporters = [
        (calibrator(c.raw_conf) if calibrator else c.raw_conf)
        for c in candidates if normalize_answer(c.answer) == winner
    ]
    if not supporters:
        return max(calibrator(c.raw_conf) if calibrator else c.raw_conf for c in candidates)
    return float(sum(supporters) / len(supporters))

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

def step_deliberation(problem, cs, backend, round_no, seed, calibrator=None, spent=0, budget=12000, use_verify=False):
    """Execute one deliberation round (CONTINUE or VERIFY) from candidate state cs."""
    added_tokens = 0
    if use_verify:
        critique = backend.generate(problem + '\nVerify the proposed answer independently: ' + consensus(cs, calibrator), action='REFINE', seed=seed + 1000 + round_no)
        added_tokens += critique.tokens
        if spent + added_tokens >= budget:
            return cs, added_tokens
        peer = critique.reasoning
    else:
        peer = '; '.join(f'answer {c.answer}, confidence {c.raw_conf:.2f}' for c in cs)
    updated = []
    for i, c in enumerate(cs):
        meta = agent_action(c, cs, calibrator)
        if meta == 'PERSIST':
            updated.append(c)
            continue
        new = backend.generate(problem, meta, peer, seed + round_no * 100 + i)
        if spent + added_tokens + new.tokens > budget:
            updated.append(c)
            continue
        added_tokens += new.tokens
        updated.append(new)
    return updated, added_tokens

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
    decide_kwargs = {
        k: settings[k]
        for k in ('stop_confidence', 'stop_disagreement', 'verify_confidence', 'verify_disagreement')
        if k in settings
    }

    def snapshot(round_number, control):
        history.append({
            'round': round_number,
            'control': control,
            'consensus': consensus(cs, calibrator),
            'features': features(cs, spent, budget, prev, calibrator, ablate=ablate),
            'tokens': spent,
            'candidates': [asdict(c) for c in cs],
        })

    for round_no in range(1, max_rounds + 1):
        f = features(cs, spent, budget, prev, calibrator, ablate=ablate)
        if mode in ('single', 'fixed'):
            action = 'STOP' if (mode == 'single' or round_no == max_rounds) else 'CONTINUE'
        else:
            action = decide(f, 'learned' if mode == 'learned' else 'heuristic', policy, allow_verify=allow_verify, **decide_kwargs)
        if round_no == max_rounds or spent >= budget:
            action = 'STOP'
        snapshot(round_no, action)
        if action == 'STOP':
            break
        if action == 'VERIFY':
            verifies += 1
        prev = consensus(cs, calibrator)
        cs, added_tokens = step_deliberation(problem, cs, backend, round_no, seed, calibrator, spent, budget, use_verify=(action == 'VERIFY'))
        spent += added_tokens

    return {
        'prediction': consensus(cs, calibrator),
        'initial_prediction': initial,
        'tokens': spent,
        'rounds': len(history),
        'verify_calls': verifies,
        'latency_sec': time.perf_counter() - started,
        'confidence': consensus_confidence(cs, calibrator),
        'history': history,
    }
