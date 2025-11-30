import json, time, hashlib

def new_qid(question: str) -> str:
    h = hashlib.md5((question + str(time.time_ns())).encode("utf-8")).hexdigest()[:10]
    return f"Q{h}"

def log_example(qid, question, context_text, answer, path="gen_eval_input.jsonl"):
    rec = {
        "qid": qid,
        "question": question,
        "context_text": list(context_text),
        "answer": answer
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
