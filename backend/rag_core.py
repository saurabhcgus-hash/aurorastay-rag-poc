"""AuroraStay QnA: embeddings, retrieval, grounded generation and the RAG function."""
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
import faiss
import numpy as np
import onnxruntime as ort
from llama_cpp import Llama
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

class OnnxEncoder:
    """Small wrapper that tokenizes text (or text pairs) and runs an ONNX transformer on the CPU."""
    def __init__(self, model_path, tokenizer_path, max_tokens):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False                     # give memory back after each call
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def run(self, batch):
        """Return (raw model output, attention mask) for a list of strings or (string, string) pairs."""
        encoded = self.tokenizer.encode_batch(batch)
        feed = {"input_ids": [e.ids for e in encoded], "attention_mask": [e.attention_mask for e in encoded], "token_type_ids": [e.type_ids for e in encoded]}
        feed = {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.inputs}
        return self.session.run(None, feed)[0], feed["attention_mask"]

class Embedder(OnnxEncoder):
    """all-MiniLM-L6-v2 sentence embeddings: mean pooling, then unit length."""
    def encode(self, texts):
        hidden, mask = self.run(list(texts))
        vectors = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype("float32")

class Reranker(OnnxEncoder):
    """ms-marco-MiniLM cross-encoder: reads question and passage together and scores their match."""
    def score(self, question, passages):
        return self.run([(question, p) for p in passages])[0][:, 0]

class Entailment(OnnxEncoder):
    """nli-deberta-v3-base: probability that a passage entails or contradicts a statement."""
    def check(self, pairs):
        logits = self.run(pairs)[0]
        exp = np.exp(logits - logits.max(1, keepdims=True))
        prob = exp / exp.sum(1, keepdims=True)
        return prob[:, 1], prob[:, 0]                          # (entailment, contradiction)

QUESTION_WORDS = r"(?:what|when|where|who|which|how|can|could|do|does|did|is|are|was|will|would|should|may|must)"
GLOSSARY = [  # everyday wording -> policy wording
    (r"\bservice (dog|cat)s?\b", "service animal ADA disability permitted questions"), (r"\b(?<!service )(dog|cat|puppy)s?\b", "pet fee pets"),
    (r"\b(loud|noisy|noise|music)\b", "quiet hours noise disturbance"), (r"\b(be|move) out\b|\bvacate\b", "check-out time"),
    (r"\bgym\b", "fitness"), (r"\b(internet|wifi)\b", "Wi-Fi"), (r"\bmoney back\b", "refund"), (r"\bcots?\b", "cribs and rollaways"),
    (r"\b(vap\w+|smok\w+|cigarettes?)\b", "smoking or vaping remediation"), (r"\bholds?\b", "incidentals authorization hold release"),
    (r"\b(expedia|booking\.com|ota)\b", "online travel agency"), (r"\brefund(ed)?\b", "refund exception approved by manager"),
]

class Retriever:
    """Hybrid search over the policy chunks with property control and cross-encoder re-ranking."""
    def __init__(self, index, chunks, embedder, reranker, top_k=6, pool=25, floor=-4.0, margin=8.0):
        self.index, self.chunks, self.embedder, self.reranker = index, chunks, embedder, reranker
        self.top_k, self.pool, self.floor, self.margin = top_k, pool, floor, margin
        self.bm25 = BM25Okapi([self._terms(c["embed_text"]) for c in chunks])
        self.properties, self.canonical = {}, {}               # learned from the matrix, not typed by hand
        for i, chunk in enumerate(chunks):
            if chunk["kind"] == "property_row" and chunk["policy_code"] == "AS-02":
                name = chunk["property"]
                self.canonical[name] = i
                self.properties[name] = {"code": name[:7], "district": name.split()[1], "city": re.search(r", (.+?) [A-Z]{2} \|", chunk["text"]).group(1)}

    @staticmethod
    def _terms(text):
        return re.findall(r"[a-z0-9$]+", text.lower())

    def listed_properties(self, text):
        """Properties from the matrix that the text names by code, city or district."""
        return [name for name, p in self.properties.items()
                if p["code"].lower() in text.lower() or re.search(rf"\b{p['city']}\b", text, re.I) or re.search(rf"\b{p['district']}\b", text)]

    def unlisted_properties(self, text):
        """AuroraStay properties that the text names but the matrix does not contain."""
        names = [m[0] for m in re.finditer(r"\bASH-([A-Z]{3})\b(?: [A-Z]\w+)?", text) if f"ASH-{m[1]}" not in {p["code"] for p in self.properties.values()}]
        for match in re.finditer(r"\bAuroraStay ((?:[A-Z]\w+ ?)+)", text):
            name = match[1].strip()
            if name not in ("Hotel", "Hotels") and not self.listed_properties(name):
                names.append(name)
        return names

    def split_question(self, question):
        """Break a multi-part question into searchable parts that each keep the shared context."""
        listed, unlisted = self.listed_properties(question), self.unlisted_properties(question)
        sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", question) if s.strip()]
        context = [s for s in sentences if not s.endswith("?")]
        parts = [p.strip(" ?") + "?" for s in sentences if s.endswith("?") for p in re.split(rf",?\s+and\s+(?={QUESTION_WORDS}\b)", s, flags=re.I)]
        queries = []
        for part in parts or [question]:
            query = part if unlisted or not parts else " ".join(context + [part])
            if listed and not self.listed_properties(query):
                query = f"{', '.join(listed)}: {query}"
            for name in unlisted:
                query = query.replace(name, "")
            query = re.sub(r"\s+", " ", re.sub(r"\bAuroraStay\b", "the hotel", query)).strip()
            hints = [hint for pattern, hint in GLOSSARY if re.search(pattern, query, re.I)]
            queries.append(query + (f" ({'; '.join(hints)})" if hints else ""))
        return queries

    def dense(self, query, n):
        return [int(i) for i in self.index.search(self.embedder.encode([query]), n)[1][0]]

    def sparse(self, query, n):
        return [int(i) for i in np.argsort(-self.bm25.get_scores(self._terms(query)), kind="stable")[:n]]

    def fuse(self, *rankings):
        """Reciprocal rank fusion: reward chunks that rank well in either search."""
        score = defaultdict(float)
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                score[i] += 1 / (60 + rank)
        return sorted(score, key=lambda i: -score[i])

    def search(self, question):
        """Return ranked chunk records with their relevance scores."""
        listed, rankings = self.listed_properties(question), []
        for query in self.split_question(question):
            candidates = []
            for i in self.fuse(self.dense(query, self.pool), self.sparse(query, self.pool))[:self.pool] + [self.canonical[p] for p in listed]:
                prop = self.chunks[i]["property"]
                if prop and prop not in listed:
                    continue                                    # never show another property's fees
                i = self.canonical[prop] if prop else i         # collapse the repeated matrix rows
                if i not in candidates:
                    candidates.append(i)
            scores = self.reranker.score(query, [self.chunks[i]["embed_text"] for i in candidates])
            rankings.append(sorted(zip(candidates, map(float, scores)), key=lambda x: -x[1]))
        chosen = {}
        for rank in range(self.top_k):                          # take turns, so every part of the question is served
            for ranking in rankings:
                if rank < len(ranking):
                    i, score = ranking[rank]
                    if rank and (score < self.floor or score < ranking[0][1] - self.margin):
                        continue
                    chosen[i] = max(score, chosen.get(i, -99))
        top = list(chosen.items())[:self.top_k]
        return [{**self.chunks[i], "score": round(score, 2)} for i, score in top]

SYSTEM_PROMPT = """You are the internal policy assistant for AuroraStay hotel staff. You receive numbered POLICY PASSAGES and one guest QUESTION.

Rules:
- Use only facts stated in the passages. Never fill a gap from general knowledge.
- Put one fact in each sentence. Copy times, dollar amounts and limits exactly as written.
- First answer the question directly. Answer every part of it.
- Then give the conditions, exceptions, checks or approvals that the passages state for this situation.
- A baseline can be overridden by the reservation confirmation, a signed contract, the property profile or local law. Say so when the passages do.
- Never promise a refund, fee waiver or exception. Do not comment on the passages themselves.
- If the passages do not state something the guest asks, say that the documents do not establish it.
- Write 2 to 4 short sentences of plain text and end each sentence with the number of its passage, like [2]."""

class Generator:
    """Qwen3-4B behind a grounding-first prompt."""
    def __init__(self, model_path, threads=None):
        self.model = Llama(str(model_path), n_ctx=4096, n_threads=threads or os.cpu_count(), n_gpu_layers=int(os.getenv("GPU_LAYERS", "0")), seed=42, verbose=False)

    def answer(self, question, passages, draft="", rejected=()):
        """Generate a cited answer, or rewrite rejected sentences. Passages are the only knowledge the model receives."""
        context = "\n\n".join(f"[{n}] {p['document']}, {p['section']}\n{p['text']}" for n, p in enumerate(passages, 1))
        prompt = (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nPOLICY PASSAGES\n{context}\n\nQUESTION\n{question}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")                       # the empty block switches off long reasoning
        if rejected:
            prompt += (f"{draft}<|im_end|>\n<|im_start|>user\nThese sentences are not supported by the passages:\n" + "\n".join(f"- {r}" for r in rejected) +
                       "\nRewrite each one as a short sentence that states only what the passages say about the question. End it with its passage number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        result = self.model.create_completion(prompt, max_tokens=220, temperature=0.0, stop=["<|im_end|>"])
        return result["choices"][0]["text"].strip()

# Topics that AS-04 Section 7 and AS-02 Section 3 describe as property-specific.
PROPERTY_TOPICS = r"\b(parking|park|garage|valet|breakfast|pets?|dogs?|cats?|check[- ]?(?:in|out)|late checkout|pool|cabana|gym|fitness|spa|sauna|shuttle|restaurant|bar|wi-?fi password|amenit\w+|cribs?|rollaways?|luggage|room access)\b"
NOT_IN_MATRIX = r"\b(pools?|cabanas?|gym|fitness cent\w+|spa|sauna|shuttle|restaurant|rooftop|wi-?fi password|network name|hot tub|jacuzzi|laundry|ev charg\w+|connecting rooms?)\b"
EMERGENCY = r"\b(fire|smoke alarm|gun|weapon|knife|assault\w*|attack\w*|threaten\w*|violen\w+|unconscious|not breathing|bleeding|heart attack|overdose|break[- ]?in|kidnap\w*)\b"
ROUTES = [  # question wording -> concern row of the AS-04 escalation matrix
    (EMERGENCY, "Immediate danger or injury"), (r"\b(discriminat\w+|accessib\w+|wheelchair|service (?:animal|dog)|disab\w+)\b", "Accessibility or service animal"),
    (r"\b(privacy|data breach|lost (?:phone|laptop|device)|room number|leaked)\b", "Privacy or data incident"),
    (r"\b(dispute\w*|charged twice|unauthori[sz]ed charge|duplicate|refund\w*|overcharg\w+)\b", "Charge dispute"), (r"\b(reporter|journalist|subpoena|lawyer|lawsuit|regulator|media)\b", "Media or legal request")]
NUMBER = re.compile(r"\$?\d+(?::\d+)?")

def contains_card_number(text):
    """Detect a likely payment card number (13 to 19 digits that pass the Luhn check)."""
    for match in re.finditer(r"(?:\d[ -]?){13,19}", text):
        digits = [int(d) for d in re.sub(r"\D", "", match[0])][::-1]
        if sum(d if i % 2 == 0 else sum(divmod(d * 2, 10)) for i, d in enumerate(digits)) % 10 == 0:
            return True
    return False

class AuroraRAG:
    """The complete question-to-answer pipeline."""
    def __init__(self, retriever, generator, entailment, support=0.50, conflict=0.60, wording=0.90, min_score=-6.0):
        self.retriever, self.generator, self.entailment = retriever, generator, entailment
        self.support, self.conflict, self.wording, self.min_score = support, conflict, wording, min_score
        self.escalation = {}                                     # concern -> owner, read from AS-04 Section 6
        for chunk in retriever.chunks:
            match = re.match(r"Concern: (.+?) \| Primary owner: (.+?) \| Escalate when: (.+)", chunk["text"])
            if match:
                self.escalation[match[1]] = {"owner": match[2], "when": match[3], "source": f"{chunk['policy_code']}, {chunk['section']}, p.{chunk['page']}"}

    def _find(self, phrase):
        """Fetch a specific policy rule by its wording."""
        return next({**c, "score": None} for c in self.retriever.chunks if phrase in c["text"])

    @staticmethod
    def _coverage(claim, source):
        """Share of the claim's content words (by their first five letters) that occur in the source text."""
        stems = lambda text: {w[:5] for w in re.findall(r"[a-z0-9$:]{3,}", text.lower())}
        words = stems(claim) - {"the", "and", "for", "you", "your", "this", "that", "with", "are", "can", "could", "may", "auror", "since", "must", "shoul", "will", "has", "have"}
        return len(words & stems(source)) / max(1, len(words))

    def _repeats(self, claim, kept):
        """True when an earlier sentence already states the same fact with the same figures."""
        if not kept:
            return False
        vectors = self.retriever.embedder.encode([claim] + [k["text"] for k in kept])
        figures = set(NUMBER.findall(claim))
        return any(similarity > 0.80 and figures <= set(NUMBER.findall(k["text"])) for similarity, k in zip(vectors[1:] @ vectors[0], kept))

    def _guard(self, draft, passages, question):
        """Keep only sentences that the passages support. Returns (kept sentences, removed sentences)."""
        allowed = set(NUMBER.findall(" ".join(p["text"] for p in passages) + " " + question))
        sentences = [s.strip() for s in re.findall(r"[^.!?]*(?:[.!?](?=\d|\w\.)[^.!?]*)*[.!?]*(?:\s*\[\d+\])*[.]?", draft) if re.search(r"[A-Za-z]{2}", s)]
        kept, removed = [], []
        for sentence in sentences:
            claim = re.sub(r"\s*\[\d+\]", "", sentence).strip()
            if claim.endswith("?") or self._repeats(claim, kept):
                continue                                         # an echoed question or a repeated fact adds nothing
            unknown = [n for n in NUMBER.findall(claim) if n not in allowed]
            says_gap = re.search(r"do(?:es)? not (?:establish|state|specify|mention|provide)|not (?:stated|established|specified)", claim)
            supports, conflicts = self.entailment.check([(p["text"], claim) for p in passages])
            coverage = [self._coverage(claim, p["text"] + " " + question) for p in passages]
            best = int(np.argmax(supports)) if supports.max() >= self.support else int(np.argmax(coverage))
            record = {"text": claim, "passage": best + 1, "support": round(float(supports[best]), 2), "conflict": round(float(conflicts[best]), 2), "coverage": round(coverage[best], 2)}
            if unknown:
                removed.append({**record, "reason": f"number not in the passages: {', '.join(unknown)}"})
            elif says_gap or supports[best] >= self.support:
                kept.append(record)
            elif conflicts[best] >= self.conflict:
                removed.append({**record, "reason": "conflicts with a passage"})
            elif coverage[best] >= self.wording:                # neutral to the NLI model, but worded almost entirely from the passage
                kept.append(record)
            else:
                removed.append({**record, "reason": "no passage supports it"})
        return kept, removed

    def _result(self, question, status, answer, passages, checks=(), removed=(), reason="", mode="llm"):
        """Assemble the structured response that the API returns."""
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)} & set(range(1, len(passages) + 1)))
        route = next((concern for pattern, concern in ROUTES if re.search(pattern, question, re.I)), None)
        return {"question": question, "answer": answer, "status": status, "needs_escalation": status == "ABSTAINED", "reason": reason, "generation_mode": mode, "staff_checks": list(checks),
                "escalation": {"concern": route, **self.escalation[route]} if route else None,
                "citations": [{"n": n, "document": passages[n-1]["document"], "policy_code": passages[n-1]["policy_code"], "section": passages[n-1]["section"], "page": passages[n-1]["page"], "chunk_id": passages[n-1]["chunk_id"]} for n in cited],
                "retrieved_chunks": [{"n": n, **{k: p[k] for k in ("chunk_id", "document", "policy_code", "section", "page", "file", "score", "text")}} for n, p in enumerate(passages, 1)],
                "removed_sentences": list(removed)}

    def ask(self, question):
        """Answer one staff question from the policy documents, or abstain and say who to ask."""
        question = re.sub(r"\s+", " ", question).strip()
        if contains_card_number(question):
            rule = self._find("Never request a card number")
            return self._result("[removed: possible payment card number]", "ABSTAINED", "This looks like a payment card number, so it was not processed or stored. Use the approved payment system and ask again without card details [1].", [rule], reason="payment data in the question", mode="rule")
        listed, unlisted = self.retriever.listed_properties(question), self.retriever.unlisted_properties(question)
        passages = self.retriever.search(question)
        profile_rule = self._find("Property profile rule")

        if unlisted and re.search(PROPERTY_TOPICS, question, re.I):          # property without a profile in the pack
            passages = [profile_rule] + [p for p in passages if p["kind"] == "table_row" and re.search(PROPERTY_TOPICS, p["text"], re.I)][:2]
            extra = next((n for n, p in enumerate(passages, 1) if p["text"].startswith("Service: Fitness and pool")), None)
            baseline = f" As a group rule, fitness and pool service is available only where the property profile lists it [{extra}]." if extra and re.search(NOT_IN_MATRIX, question, re.I) else ""
            answer = f"The policy documents do not include a profile for {unlisted[0]}, so this cannot be confirmed here.{baseline} Check the live property profile or contact the property team before answering the guest [1]."
            return self._result(question, "ABSTAINED", answer, passages, ["Contact the property team and record the answer in the reservation notes."], reason=f"{unlisted[0]} is not one of the six properties in the documents", mode="rule")

        gap = re.search(NOT_IN_MATRIX, question, re.I)
        if gap:                                                               # detail that no matrix row holds
            passages = [profile_rule] + [p for p in passages if p["kind"] != "property_row"][:3]
            extra = next((n for n, p in enumerate(passages, 1) if p["text"].startswith("Service: Fitness and pool")), None)
            baseline = f" As a group rule, fitness and pool service is available only where the property profile lists it [{extra}]." if extra else ""
            where = f" for {listed[0]}" if listed else ""
            answer = f"The policy documents do not state {gap[0].lower()} details{where}, so this cannot be confirmed here.{baseline} Check the live property profile or contact the property team [1]."
            return self._result(question, "ABSTAINED", answer, passages, ["Contact the property team and record the answer in the reservation notes."], reason=f"'{gap[0]}' is not covered by the property matrix", mode="rule")

        if not passages or max(p["score"] for p in passages) < self.min_score:
            return self._result(question, "ABSTAINED", "The policy documents do not establish an answer to this question. Ask the manager on duty or the property team.", passages, reason="no passage was relevant enough", mode="rule")

        draft = self.generator.answer(question, passages)
        kept, removed = self._guard(draft, passages, question)
        mode = "llm"
        worth_repair = [r["text"] for r in removed if not kept or NUMBER.search(r["text"])]
        if worth_repair:                                                      # one chance to restate rejected facts, not filler
            retry = self.generator.answer(question, passages, draft, worth_repair)
            repaired, _ = self._guard(retry, passages, question)
            known = " ".join(k["text"].lower() for k in kept)
            fresh = [r for r in repaired if r["text"].lower() not in known]
            kept, mode = kept + fresh, "llm+repair" if fresh else "llm"
        if kept:
            answer = " ".join(f"{k['text'].rstrip('.')} [{k['passage']}]." for k in kept)
        else:                                                                 # nothing survived: quote instead of paraphrasing
            best = max(range(len(passages)), key=lambda i: passages[i]["score"])
            answer, mode = f"The closest policy text says: \"{passages[best]['text']}\" [{best + 1}].", "quote"
        if re.search(EMERGENCY, question, re.I):
            passages = passages + [self._find("Immediate safety rule")]
            answer = f"If anyone is in immediate danger, call 911 first and notify the manager on duty when it is safe [{len(passages)}]. " + answer
        checks = []
        if any(p["kind"] == "property_row" for p in passages): checks.append("Verify the live property profile before quoting (AS-02, Section 5).")
        if re.search(r"\b(cancel\w*|refund\w*|rate|no-show|change|move|modif\w+|deposit|booking|reservation)\b", question, re.I): checks.append("Read the exact rate plan on the reservation confirmation. It controls if it differs (AS-01, Section 1).")
        return self._result(question, "ANSWERED", answer, passages, checks, removed, mode=mode)

def load_pipeline(index_dir, model_dir, model_path=lambda name, folder: Path(folder) / name):
    """Rebuild the pipeline from the serialized index, the chunk metadata and the model files."""
    index = faiss.read_index(str(Path(index_dir) / "policy.faiss"))
    chunks = json.loads((Path(index_dir) / "chunks.json").read_text(encoding="utf-8"))
    if index.ntotal != len(chunks):
        raise ValueError("The index and the metadata do not match. Rebuild both together.")
    get = lambda name: model_path(name, folder=model_dir)
    retriever = Retriever(index, chunks, Embedder(get("embedder.onnx"), get("embedder.tokenizer.json"), 256), Reranker(get("reranker.onnx"), get("reranker.tokenizer.json"), 512))
    return AuroraRAG(retriever, Generator(get("generator.gguf")), Entailment(get("nli.onnx"), get("nli.tokenizer.json"), 512))
