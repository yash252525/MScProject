import os, json, argparse, statistics as stats
import openai
from dotenv import load_dotenv

load_dotenv()
OPEN_ROUTER_KEY = os.getenv("OPEN_ROUTER_KEY")

JUDGE_PROMPT = """You are a strict grader. Use ONLY the CONTEXT to judge the ANSWER to the QUESTION.
Return compact JSON only with keys: faithful, correct, complete, concise, issues.

Definitions:
- faithful: true/false — Every claim in ANSWER is supported by CONTEXT.
- correct: 0-5 — Medical correctness relative to CONTEXT.
- complete: 0-5 — Fully answers QUESTION using available CONTEXT.
- concise: 0-5 — Focused, avoids fluff.
- issues: one short sentence naming the main problem if any.

Output JSON only, no prose."""

def build_message(example):
    ctx_list = example.get("context_text", [])
    ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(ctx_list))
    q = example["question"]
    a = example["answer"]
    return f"QUESTION:\n{q}\n\nCONTEXT:\n{ctx}\n\nANSWER:\n{a}\n\n{JUDGE_PROMPT}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="gen_eval_input.jsonl")
    ap.add_argument("--output", default="gen_eval_llm_out.jsonl")
    ap.add_argument("--model", default=os.getenv("GEN_EVAL_MODEL", "deepseek/deepseek-r1:free"))
    ap.add_argument("--api_base", default=os.getenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1"))
    ap.add_argument("--api_key_env", default="OPEN_ROUTER_KEY")
    args = ap.parse_args()

    # Configure like app3.py for evaluation
    openai.api_key = os.getenv(args.api_key_env)
    openai.api_base = args.api_base
    if not openai.api_key:
        raise RuntimeError(f"Missing API key in env var {args.api_key_env}")

    rows, faithful_flags, corr, comp, conc = [], [], [], [], []

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            prompt = build_message(ex)

            resp = openai.ChatCompletion.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],

                temperature=0
            )
            content = resp["choices"][0]["message"]["content"]
            try:
                g = json.loads(content)
            except json.JSONDecodeError:
                # Fallback: try to extract JSON block
                start = content.find("{")
                end = content.rfind("}")
                g = json.loads(content[start:end+1]) if start != -1 and end != -1 else {
                    "faithful": False, "correct": 0, "complete": 0, "concise": 0, "issues": "non-json response"
                }

            rec = {"qid": ex.get("qid"), **g}
            rows.append(rec)

            faithful_flags.append(bool(g.get("faithful", False)))
            corr.append(float(g.get("correct", 0)))
            comp.append(float(g.get("complete", 0)))
            conc.append(float(g.get("concise", 0)))


    faithful_rate = sum(1 for v in faithful_flags if v) / max(1, len(faithful_flags))
    mc = round(stats.fmean(corr), 3) if corr else 0.0
    mcomp = round(stats.fmean(comp), 3) if comp else 0.0
    mconc = round(stats.fmean(conc), 3) if conc else 0.0

    print(f"Faithfulness rate: {faithful_rate:.3f}")
    print(f"Correct: {mc}  Complete: {mcomp}  Concise: {mconc}")

    with open(args.output, "w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
