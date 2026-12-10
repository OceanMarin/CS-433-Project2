#!/usr/bin/env python3
"""
Independent CPU-only decontamination scanner for all data sources in the submitted lineages,
Magicoder (W37/W44), and RL sources (prepare_data --rl).

Uses worker-side file reading (parquet row groups / JSONL byte ranges) and PyArrow C++ RE2
prefilters + lossless 2-word anchor-jump n-gram matching.

Checks against the 638 validation items in data/val/:
  1. pipeline_repro: exact replication of scripts/decontaminate.py (13/8/short-verbatim on prompt||question)
  2. exact_question: exact match of normalized question text (alnum & whitespace-collapsed, substring & turn)
  3. ngram13_prob: GPT-3 style 13-gram word overlap on problem text (prompt||question)
  4. ngram13_question: 13-gram word overlap on rendered question (non-boilerplate) & whitespace 13-grams
  5. mbpp_func_assert: MBPP function-name + test-assert overlap (and def/call variants)
  6. arith_verbatim: Arithmetic validation expressions appearing verbatim in training text

Run on Kuma login node (CPU only, no GPU):
  python3 runs/decontamination/scan.py --only finemath_fullbudget --workers 16 --out out.json
"""

import argparse
import glob
import json
import os
import re
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

WORD_RE = re.compile(r"[a-z0-9]+")

ARITH_BIN_RE = re.compile(
    r"(?<![0-9.a-zA-Z_])(\d{1,3})\s*(\+|-|\*|×|(?<=\s)x(?=\s)|\bplus\b|\bminus\b|\btimes\b)\s*(\d{1,3})(?![0-9.a-zA-Z_])",
    re.IGNORECASE,
)
ARITH_COMP_RE = re.compile(
    r"(?<![0-9.a-zA-Z_])\(\s*(\d)\s*([+\-*])\s*(\d)\s*\)\s*([+\-*])\s*(\d)(?![0-9.a-zA-Z_])"
)
ARITH_PIPE_RE = re.compile(r"(?<![a-z0-9])what[^a-z0-9]+is[^a-z0-9]+\d{1,3}(?![a-z0-9])")

OP_NORM = {
    "+": "plus",
    "plus": "plus",
    "-": "minus",
    "minus": "minus",
    "*": "times",
    "×": "times",
    "x": "times",
    "times": "times",
}

METRICS = [
    "pipeline_repro",
    "exact_alnum_sub",
    "exact_ws_sub",
    "exact_user_turn",
    "ngram13_prob",
    "ngram13_question",
    "ngram13_ws",
    "mbpp_def_ep",
    "mbpp_ep_plus_assert",
    "mbpp_def_plus_assert",
    "mbpp_ep_plus_call_cmp",
    "arith_verbatim_all",
    "arith_verbatim_clean",
    "arith_verbatim_with_ans",
]


def doc_text(doc):
    """Exact mirror of nanochat/datapipe.py:doc_text."""
    if isinstance(doc, str):
        return doc
    parts = []
    for message in doc["messages"]:
        content = message["content"]
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.extend(p["text"] for p in content)
    return "\n".join(parts)


def user_text(doc):
    if isinstance(doc, str):
        return ""
    parts = []
    for message in doc["messages"]:
        if message.get("role") == "user":
            content = message["content"]
            if isinstance(content, str):
                parts.append(content)
            else:
                parts.extend(p["text"] for p in content)
    return "\n".join(parts)


def load_suite_items(suite_dir):
    items = []
    for family in ("math", "code"):
        for path in sorted(glob.glob(os.path.join(suite_dir, f"{family}_*.jsonl"))):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
    assert len(items) == 638, f"Expected 638 val items, got {len(items)}"
    return items


def ngrams_words(words, n):
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def build_eval_structures(items):
    pipe_index = defaultdict(list)
    ng13_prob = defaultdict(list)
    ng13_q = defaultdict(list)
    ng13_ws = defaultdict(list)
    exact_specs = {}

    mbpp_specs = {}
    ep_to_items = defaultdict(list)
    all_eps = set()

    arith_bin_map = {}
    arith_comp_map = {}

    for it in items:
        iid = it["id"]
        sub = it["subset"]
        prob = it.get("prompt") or it["question"]
        q = it["question"]

        prob_words = WORD_RE.findall(prob.lower())
        q_words = WORD_RE.findall(q.lower())

        g_pipe = ngrams_words(prob_words, 13) or ngrams_words(prob_words, 8)
        if not g_pipe and len(prob_words) >= 3:
            g_pipe = {" ".join(prob_words)}
        for g in g_pipe:
            pipe_index[g].append(iid)

        for g in ngrams_words(prob_words, 13):
            ng13_prob[g].append(iid)

        if sub != "python_math":
            for g in ngrams_words(q_words, 13):
                ng13_q[g].append(iid)
        if sub == "mbpp_easy":
            for a in it.get("visible_tests", []):
                aw = WORD_RE.findall(a.lower())
                for g in ngrams_words(aw, 13):
                    ng13_q[g].append(iid)

        prob_ws = prob.lower().split()
        for g in ngrams_words(prob_ws, 13):
            ng13_ws[g].append(iid)
        if sub != "python_math":
            q_ws = q.lower().split()
            for g in ngrams_words(q_ws, 13):
                ng13_ws[g].append(iid)

        prob_alnum = " ".join(prob_words)
        q_alnum = " ".join(q_words)
        prob_ws_str = " ".join(prob.lower().split())
        q_ws_str = " ".join(q.lower().split())
        anchor_k = 13 if len(prob_words) >= 13 else (8 if len(prob_words) >= 8 else len(prob_words))
        anchor = " ".join(prob_words[:anchor_k])
        exact_specs[iid] = {
            "subset": sub,
            "prob_alnum": prob_alnum,
            "q_alnum": q_alnum,
            "prob_ws": prob_ws_str,
            "q_ws": q_ws_str,
            "anchor": anchor,
            "anchor_k": anchor_k,
        }

        if sub == "mbpp_easy":
            ep = it["entry_point"]
            all_eps.add(ep)
            ep_to_items[ep].append(iid)
            assert_lines = []
            for a in it.get("visible_tests", []):
                if ep in a:
                    assert_lines.append(a.strip())
            for line in it.get("test", "").splitlines():
                ls = line.strip()
                if re.match(r"^assert\b", ls) and ep in ls and ls not in assert_lines:
                    assert_lines.append(ls)
            norm_asserts = []
            norm_calls = []
            for a in assert_lines:
                na = re.sub(r"\s+", "", a)
                norm_asserts.append(na)
                if na.startswith("assert"):
                    norm_calls.append(na[len("assert") :])
            mbpp_specs[iid] = {
                "ep": ep,
                "asserts_raw": assert_lines,
                "norm_asserts": list(dict.fromkeys(norm_asserts)),
                "norm_calls": list(dict.fromkeys(norm_calls)),
            }

        if sub == "arithmetic":
            m = re.match(r"^What is (-?\d+) (plus|minus|times) (-?\d+)\?$", q)
            if m:
                a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                arith_bin_map[(a, op, b)] = (iid, str(it["answer"]))
            else:
                m2 = re.match(r"^What is \((\d+) ([+\-*]) (\d+)\) ([+\-*]) (\d+)\?$", q)
                assert m2, q
                key = (
                    int(m2.group(1)),
                    OP_NORM[m2.group(2)],
                    int(m2.group(3)),
                    OP_NORM[m2.group(4)],
                    int(m2.group(5)),
                )
                arith_comp_map[key] = (iid, str(it["answer"]))

    anchor_map = defaultdict(list)
    for iid, sp in exact_specs.items():
        anchor_map[sp["anchor"]].append(iid)

    # Background English/math/code frequency ranking so anchors pick genuinely rare words
    common_words_ordered = (
        "the of a to is and 1 2 in c x 0 3 that for i you 5 4 this are it by s be n we on with as "
        "from or at not have an can which if 6 7 8 9 10 y b d e f p t r m k l u v z w q j h g "
        "what do where first same right no need its point know because since left should may "
        "will would could must shall might than then so but about up out also only just "
        "def return import class while try except print len range int str float list dict set "
        "tuple true false none self how many find write function python number numbers "
        "given array string element elements two one three four five six seven eight nine ten "
        "get make check value values each all some any more most other using use code test your "
        "pass assert solution problem computes returns numerical answer plus minus times equal "
        "sum product total difference 11 12 13 14 15 16 17 18 19 20 21 22 24 25 26 27 28 30 32 "
        "35 36 40 42 45 48 50 60 64 70 72 75 80 90 100 200 500 1000 "
        "there their they them these those been being were was had has have does did when why who "
        "both either neither between through after over under around among into onto upon per "
        "such same next last new old large small high low long short min max add subtract multiply "
        "divide power square cube root line area side angle equation formula graph function "
        "step steps time hours minutes days years money dollars cents total average ratio percent "
        "integer integers positive negative real complex matrix vector polynomial degree "
        "every many much another around away back best better big called came come day down even "
        "ever far few found full gave goes going good got great half hand help here home house "
        "however keep kind knew large later less life like little long look made man men name near "
        "never now often once open order our own part people place put quite read real really room "
        "said saw say says second see seem several she show side something soon still story sure "
        "take tell thing things think though thought today together told too took top toward turn "
        "until used very want water way week well went white whole work world year yet young".split()
    )
    common_pri = {w: 10000 - idx for idx, w in enumerate(common_words_ordered)}

    gram_df = Counter()
    gram_info = {}
    for kn, d in (("pipe", pipe_index), ("ng13p", ng13_prob), ("ng13q", ng13_q), ("anc", anchor_map)):
        for g, iids in d.items():
            gram_info.setdefault(g, {})[kn] = tuple(iids)
            for w in set(g.split(" ")):
                gram_df[w] += 1

    def word_cost(w):
        return (common_pri.get(w, 0), w.isdigit() and len(w) <= 2, gram_df[w], -len(w))

    # Separate 5-word arithmetic grams ("what is <num> ...") -> handled by RE2 re2_arith5
    by_anchor = defaultdict(lambda: defaultdict(set))
    arith5_grams = {}
    for g in gram_info:
        ws = g.split(" ")
        if len(ws) == 5 and ws[0] == "what" and ws[1] == "is":
            arith5_grams[g] = gram_info[g]
            continue
        off = min(range(len(ws)), key=lambda idx: word_cost(ws[idx]))
        by_anchor[ws[off]][(off, len(ws))].add(g)

    compiled_anchors = {}
    for w, groups in by_anchor.items():
        lst = []
        for (off, k), grams in groups.items():
            cand_offs = [j for j in range(k) if j != off]
            best_j = min(cand_offs, key=lambda j: sum(word_cost(g.split(" ")[j])[0] + 1 for g in grams))
            allowed = frozenset(g.split(" ")[best_j] for g in grams)
            lst.append((off, k, best_j, allowed, frozenset(grams)))
        compiled_anchors[w] = lst
    anchor_vocab = frozenset(compiled_anchors.keys())

    ws_pair_set = set()
    ws_anchor_vocab = set()
    all_13_alnum = set(ng13_prob) | set(ng13_q)
    for g in ng13_ws:
        parts = g.split(" ")
        ws_pair_set.add((parts[0], parts[1]))
        alnum_ws = WORD_RE.findall(g)
        if len(alnum_ws) < 13 or not any(" ".join(alnum_ws[i : i + 13]) in all_13_alnum for i in range(len(alnum_ws) - 12)):
            if alnum_ws:
                ws_anchor_vocab.add(min(alnum_ws, key=word_cost))

    sorted_eps = sorted(all_eps, key=len, reverse=True)
    ep_pat = "|".join(re.escape(ep) for ep in sorted_eps)
    mbpp_ep_re = re.compile(rf"\b({ep_pat})\b")
    mbpp_def_re = re.compile(rf"\bdef\s+({ep_pat})\s*\(")

    # C++ RE2 patterns for PyArrow batch prefiltering (~300-800 MB/s)
    arith_alts = []
    for a, op, b in arith_bin_map:
        op_re = r"(?:\+|\bplus\b)" if op == "plus" else (r"(?:-|\bminus\b)" if op == "minus" else r"(?:\*|×|\sx\s|\btimes\b)")
        arith_alts.append(rf"0*{a}\s*{op_re}\s*0*{b}")
    for a, op1, b, op2, c in arith_comp_map:
        o1 = {"plus": r"\+", "minus": r"-", "times": r"\*"}[op1]
        o2 = {"plus": r"\+", "minus": r"-", "times": r"\*"}[op2]
        arith_alts.append(rf"\(\s*0*{a}\s*{o1}\s*0*{b}\s*\)\s*{o2}\s*0*{c}")
    re2_arith = r"(?i)(^|[^0-9.a-zA-Z_])(?:" + "|".join(arith_alts) + r")($|[^0-9.a-zA-Z_])"
    re2_arith5 = r"(?i)(^|[^a-zA-Z0-9])what[^a-zA-Z0-9]+is[^a-zA-Z0-9]+[0-9]{1,3}($|[^a-zA-Z0-9])"
    re2_mbpp = r"\b(?:" + "|".join(re.escape(ep) for ep in sorted_eps) + r")\b"

    return {
        "gram_info": gram_info,
        "arith5_grams": arith5_grams,
        "compiled_anchors": compiled_anchors,
        "anchor_vocab": anchor_vocab,
        "ng13_ws": dict(ng13_ws),
        "ws_pair_set": ws_pair_set,
        "ws_anchor_vocab": frozenset(ws_anchor_vocab),
        "exact_specs": exact_specs,
        "mbpp_specs": mbpp_specs,
        "ep_to_items": dict(ep_to_items),
        "mbpp_ep_re": mbpp_ep_re,
        "mbpp_def_re": mbpp_def_re,
        "arith_bin_map": arith_bin_map,
        "arith_comp_map": arith_comp_map,
        "re2_arith": re2_arith,
        "re2_arith5": re2_arith5,
        "re2_mbpp": re2_mbpp,
    }


_CTX = None
_PQ_CACHE = {}


def _init_worker(suite_dir):
    global _CTX
    items = load_suite_items(suite_dir)
    _CTX = build_eval_structures(items)


def _scan_one_doc(doc_ref, text, u_text, check_mbpp=True, check_arith=True, check_arith5=True):
    ctx = _CTX
    gram_info = ctx["gram_info"]
    arith5_grams = ctx["arith5_grams"]
    compiled_anchors = ctx["compiled_anchors"]
    anchor_vocab = ctx["anchor_vocab"]
    ng13_ws = ctx["ng13_ws"]
    ws_pair_set = ctx["ws_pair_set"]
    ws_anchor_vocab = ctx["ws_anchor_vocab"]
    exact_specs = ctx["exact_specs"]
    mbpp_specs = ctx["mbpp_specs"]
    ep_to_items = ctx["ep_to_items"]
    mbpp_ep_re = ctx["mbpp_ep_re"]
    mbpp_def_re = ctx["mbpp_def_re"]
    arith_bin_map = ctx["arith_bin_map"]
    arith_comp_map = ctx["arith_comp_map"]

    t_low = text.lower()
    words = WORD_RE.findall(t_low)
    nw = len(words)

    doc_hit = {}

    if nw >= 5:
        pipe_items = set()
        ng13_prob_items = set()
        ng13_q_items = set()
        cand_exact_items = set()
        if not anchor_vocab.isdisjoint(words):
            for idx, w in enumerate(words):
                rules = compiled_anchors.get(w)
                if rules is None:
                    continue
                for off, k, j2, allowed, grams in rules:
                    s = idx - off
                    if s >= 0 and s + k <= nw and words[s + j2] in allowed:
                        g = " ".join(words[s : s + k])
                        if g in grams:
                            info = gram_info[g]
                            if "pipe" in info:
                                pipe_items.update(info["pipe"])
                            if "ng13p" in info:
                                ng13_prob_items.update(info["ng13p"])
                            if "ng13q" in info:
                                ng13_q_items.update(info["ng13q"])
                            if "anc" in info:
                                cand_exact_items.update(info["anc"])

        if check_arith5 and "what" in t_low and ARITH_PIPE_RE.search(t_low):
            for i in range(nw - 4):
                if words[i] == "what" and words[i + 1] == "is":
                    g = " ".join(words[i : i + 5])
                    if g in arith5_grams:
                        info = arith5_grams[g]
                        if "pipe" in info:
                            pipe_items.update(info["pipe"])
                        if "anc" in info:
                            cand_exact_items.update(info["anc"])

        ws_tokens = None
        ng13_ws_items = set()
        if ng13_prob_items or ng13_q_items or not ws_anchor_vocab.isdisjoint(words):
            ws_tokens = t_low.split()
            nws = len(ws_tokens)
            if nws >= 13:
                for i in range(nws - 12):
                    if (ws_tokens[i], ws_tokens[i + 1]) in ws_pair_set:
                        g = " ".join(ws_tokens[i : i + 13])
                        if g in ng13_ws:
                            ng13_ws_items.update(ng13_ws[g])

        if pipe_items:
            doc_hit["pipeline_repro"] = sorted(pipe_items)
        if ng13_prob_items:
            doc_hit["ngram13_prob"] = sorted(ng13_prob_items)
        if ng13_q_items:
            doc_hit["ngram13_question"] = sorted(ng13_q_items)
        if ng13_ws_items:
            doc_hit["ngram13_ws"] = sorted(ng13_ws_items)

        if cand_exact_items:
            if ws_tokens is None:
                ws_tokens = t_low.split()
            doc_alnum = " " + " ".join(words) + " "
            doc_ws = " ".join(ws_tokens)
            u_ws = " ".join(u_text.lower().split()) if u_text else ""
            exact_alnum = []
            exact_ws = []
            exact_turn = []
            for iid in cand_exact_items:
                sp = exact_specs[iid]
                if f" {sp['prob_alnum']} " in doc_alnum:
                    exact_alnum.append(iid)
                if sp["q_ws"] in doc_ws or sp["prob_ws"] in doc_ws:
                    exact_ws.append(iid)
                if u_ws and (u_ws == sp["q_ws"] or u_ws == sp["prob_ws"]):
                    exact_turn.append(iid)
            if exact_alnum:
                doc_hit["exact_alnum_sub"] = sorted(exact_alnum)
            if exact_ws:
                doc_hit["exact_ws_sub"] = sorted(exact_ws)
            if exact_turn:
                doc_hit["exact_user_turn"] = sorted(exact_turn)

    if check_mbpp and ("assert" in text or "def" in text or ("(" in text and ("==" in text or "isclose" in text))):
        ep_matches = set(mbpp_ep_re.findall(text))
        if ep_matches:
            def_matches = set(mbpp_def_re.findall(text))
            has_assert = "assert" in text
            stripped_text = None
            ep_assert_hits = []
            def_assert_hits = []
            ep_call_hits = []
            def_only_hits = []
            for ep in ep_matches:
                is_def = ep in def_matches
                for iid in ep_to_items[ep]:
                    sp = mbpp_specs[iid]
                    if is_def:
                        def_only_hits.append(iid)
                    if stripped_text is None and (
                        has_assert or f"{ep}(" in text or re.search(rf"\b{re.escape(ep)}\s*\(", text)
                    ):
                        stripped_text = re.sub(r"\s+", "", text)
                    if stripped_text is not None:
                        if has_assert and any(na in stripped_text for na in sp["norm_asserts"]):
                            ep_assert_hits.append(iid)
                            if is_def:
                                def_assert_hits.append(iid)
                        elif any(nc in stripped_text for nc in sp["norm_calls"]):
                            ep_call_hits.append(iid)
            if def_only_hits:
                doc_hit["mbpp_def_ep"] = sorted(set(def_only_hits))
            if ep_assert_hits:
                doc_hit["mbpp_ep_plus_assert"] = sorted(set(ep_assert_hits))
            if def_assert_hits:
                doc_hit["mbpp_def_plus_assert"] = sorted(set(def_assert_hits))
            if ep_call_hits:
                doc_hit["mbpp_ep_plus_call_cmp"] = sorted(set(ep_call_hits))

    if check_arith:
        arith_all = []
        arith_clean = []
        arith_with_ans = []
        for m in ARITH_BIN_RE.finditer(text):
            a = int(m.group(1))
            op = OP_NORM[m.group(2).lower()]
            b = int(m.group(3))
            key = (a, op, b)
            if key in arith_bin_map:
                iid, ans = arith_bin_map[key]
                s_idx, e_idx = m.start(), m.end()
                prev_ch = text[s_idx - 1] if s_idx > 0 else " "
                next_ch = text[e_idx] if e_idx < len(text) else " "
                raw_op = m.group(2)
                is_tight = (
                    (m.group(0).find(" ") == -1)
                    and (m.group(0).find("\t") == -1)
                    and (m.group(0).find("\n") == -1)
                )
                is_dirty = prev_ch in "-/:" or (is_tight and raw_op == "-" and next_ch in "-/:")
                tail = text[e_idx : e_idx + 24]
                has_ans = bool(re.match(rf"^\s*(?:==|=|is)\s*{re.escape(ans)}(?![0-9.])", tail, re.IGNORECASE))
                arith_all.append((iid, m.group(0)))
                if not is_dirty:
                    arith_clean.append((iid, m.group(0)))
                if has_ans and not is_dirty:
                    arith_with_ans.append((iid, m.group(0) + tail[: len(ans) + 4].strip()))

        if "(" in text:
            for m in ARITH_COMP_RE.finditer(text):
                key = (
                    int(m.group(1)),
                    OP_NORM[m.group(2)],
                    int(m.group(3)),
                    OP_NORM[m.group(4)],
                    int(m.group(5)),
                )
                if key in arith_comp_map:
                    iid, ans = arith_comp_map[key]
                    e_idx = m.end()
                    tail = text[e_idx : e_idx + 24]
                    has_ans = bool(re.match(rf"^\s*(?:==|=|is)\s*{re.escape(ans)}(?![0-9.])", tail, re.IGNORECASE))
                    arith_all.append((iid, m.group(0)))
                    arith_clean.append((iid, m.group(0)))
                    if has_ans:
                        arith_with_ans.append((iid, m.group(0)))

        if arith_all:
            doc_hit["arith_verbatim_all"] = sorted({iid for iid, _ in arith_all})
            doc_hit["_arith_snippets_all"] = [s for _, s in arith_all[:3]]
        if arith_clean:
            doc_hit["arith_verbatim_clean"] = sorted({iid for iid, _ in arith_clean})
            doc_hit["_arith_snippets_clean"] = [s for _, s in arith_clean[:3]]
        if arith_with_ans:
            doc_hit["arith_verbatim_with_ans"] = sorted({iid for iid, _ in arith_with_ans})

    if doc_hit:
        doc_hit["_doc_ref"] = doc_ref
        doc_hit["_snippet"] = text[:260].replace("\n", "\\n")
        return doc_hit
    return None


def _scan_arrow_chunk(arr, doc_refs, u_texts):
    ctx = _CTX
    m_arith = pc.match_substring_regex(arr, ctx["re2_arith"]).to_pylist()
    m_arith5 = pc.match_substring_regex(arr, ctx["re2_arith5"]).to_pylist()
    m_mbpp = pc.match_substring_regex(arr, ctx["re2_mbpp"]).to_pylist()
    texts = arr.to_pylist()
    hits = []
    n_chars = 0
    for j, t in enumerate(texts):
        n_chars += len(t)
        h = _scan_one_doc(
            doc_refs[j],
            t,
            u_texts[j],
            check_mbpp=bool(m_mbpp[j]),
            check_arith=bool(m_arith[j]),
            check_arith5=bool(m_arith5[j]),
        )
        if h is not None:
            hits.append(h)
    return len(texts), n_chars, hits


def _worker_parquet_rg(task):
    fpath, rg_idx = task
    pf = _PQ_CACHE.get(fpath)
    if pf is None:
        if len(_PQ_CACHE) > 4:
            _PQ_CACHE.clear()
        pf = pq.ParquetFile(fpath)
        _PQ_CACHE[fpath] = pf
    arr = pf.read_row_group(rg_idx, columns=["text"]).column(0)
    bname = os.path.basename(fpath)
    n = len(arr)
    doc_refs = [f"{bname}:rg{rg_idx}:{j}" for j in range(n)]
    u_texts = [""] * n
    return _scan_arrow_chunk(arr, doc_refs, u_texts)


def _worker_jsonl_range(task):
    fpath, start, end = task
    texts = []
    u_texts = []
    doc_refs = []
    idx = 0
    with open(fpath, "rb") as f:
        f.seek(start)
        pos = start
        while pos < end:
            line = f.readline()
            if not line:
                break
            pos += len(line)
            s = line.decode("utf-8").strip()
            if not s:
                continue
            doc = json.loads(s)
            texts.append(doc_text(doc))
            u_texts.append(user_text(doc))
            idx += 1
            doc_refs.append(f"{start}:{idx}")
    if not texts:
        return 0, 0, []
    return _scan_arrow_chunk(pa.array(texts, type=pa.large_string()), doc_refs, u_texts)


def make_tasks(spec):
    kind = spec["kind"]
    path = spec["path"]
    if kind == "parquet":
        tasks = []
        for fpath in sorted(glob.glob(os.path.join(path, "train", "part_*.parquet"))):
            n_rg = pq.ParquetFile(fpath).num_row_groups
            for rg in range(n_rg):
                tasks.append((fpath, rg))
        return _worker_parquet_rg, tasks
    else:
        fpath = os.path.join(path, "train.jsonl")
        size = os.path.getsize(fpath)
        chunk_bytes = max(1 << 20, size // 64)
        tasks = []
        with open(fpath, "rb") as f:
            pos = 0
            while pos < size:
                end = min(size, pos + chunk_bytes)
                if end < size:
                    f.seek(end)
                    f.readline()
                    end = f.tell()
                tasks.append((fpath, pos, end))
                pos = end
        return _worker_jsonl_range, tasks


def scan_source(name, spec, pool, suite_items):
    t0 = time.time()
    m = json.load(open(os.path.join(spec["path"], "manifest.json"), "r", encoding="utf-8"))
    counts = m["counts"]
    train_chars = m["train_chars"]
    fp = m["fingerprint"]
    decontam_meta = m["decontamination"]

    worker_fn, tasks = make_tasks(spec)
    doc_counts = {mt: 0 for mt in METRICS}
    hit_items = {mt: set() for mt in METRICS}
    examples = {mt: [] for mt in METRICS}
    item_doc_freq = {mt: Counter() for mt in METRICS}

    scanned_docs = 0
    scanned_chars = 0
    done_tasks = 0
    total_tasks = len(tasks)
    next_log = max(1, total_tasks // 10)

    for n_d, n_c, res_list in pool.imap_unordered(worker_fn, tasks, chunksize=2):
        scanned_docs += n_d
        scanned_chars += n_c
        done_tasks += 1
        for rec in res_list:
            for mt in METRICS:
                if mt in rec:
                    doc_counts[mt] += 1
                    hit_items[mt].update(rec[mt])
                    for iid in rec[mt]:
                        item_doc_freq[mt][iid] += 1
                    if len(examples[mt]) < 8:
                        ex = {"doc_ref": rec["_doc_ref"], "items": rec[mt][:5], "snippet": rec["_snippet"]}
                        if mt == "arith_verbatim_all" and "_arith_snippets_all" in rec:
                            ex["matched_exprs"] = rec["_arith_snippets_all"]
                        if mt == "arith_verbatim_clean" and "_arith_snippets_clean" in rec:
                            ex["matched_exprs"] = rec["_arith_snippets_clean"]
                        examples[mt].append(ex)
        if done_tasks % next_log == 0 or done_tasks == total_tasks:
            print(
                f"  [{name}] {done_tasks}/{total_tasks} chunks ({scanned_docs:,} docs, {time.time()-t0:.1f}s)",
                flush=True,
            )

    assert scanned_docs == counts["train"], f"{name}: scanned {scanned_docs} != manifest {counts['train']}"

    subset_sizes = Counter(it["subset"] for it in suite_items)
    subset_hits = {}
    for mt in METRICS:
        by_sub = Counter(iid.split("/")[0] for iid in hit_items[mt])
        subset_hits[mt] = {
            sub: {
                "hit": by_sub.get(sub, 0),
                "total": subset_sizes[sub],
                "frac": by_sub.get(sub, 0) / subset_sizes[sub],
            }
            for sub in sorted(subset_sizes)
        }

    elapsed = time.time() - t0
    print(
        f"[{name}] DONE {scanned_docs:,} docs in {elapsed:.1f}s | "
        f"pipe={doc_counts['pipeline_repro']} exact_alnum={doc_counts['exact_alnum_sub']} "
        f"ng13_prob={doc_counts['ngram13_prob']} ng13_q={doc_counts['ngram13_question']} "
        f"mbpp_ep+assert={doc_counts['mbpp_ep_plus_assert']} ({len(hit_items['mbpp_ep_plus_assert'])}/91) "
        f"arith_clean={doc_counts['arith_verbatim_clean']} ({len(hit_items['arith_verbatim_clean'])}/200)",
        flush=True,
    )

    return {
        "name": name,
        "kind": spec["kind"],
        "path": spec["path"],
        "fingerprint": fp,
        "manifest_counts": counts,
        "manifest_decontamination": decontam_meta,
        "train_docs": scanned_docs,
        "train_chars": scanned_chars,
        "elapsed_sec": round(elapsed, 2),
        "doc_counts": doc_counts,
        "unique_val_items_hit": {mt: sorted(hit_items[mt]) for mt in METRICS},
        "item_doc_freq": {mt: dict(item_doc_freq[mt].most_common()) for mt in METRICS},
        "subset_hits": subset_hits,
        "examples": examples,
    }


DEFAULT_SOURCES = {
    "fineweb": {
        "kind": "parquet",
        "path": "/scratch/bche/cs433-pretraining-mixture-a5c7c4a/corpus/data/fineweb",
    },
    "finemath_fullbudget": {
        "kind": "parquet",
        "path": "/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/data/finemath_fullbudget",
    },
    "codeparrot_fullbudget": {
        "kind": "parquet",
        "path": "/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/data/codeparrot_fullbudget",
    },
    "gsm8k": {
        "kind": "jsonl",
        "path": "/scratch/bche/cs433-base-selection-9796ab9/d14/nanochat/data/sft/gsm8k",
    },
    "mbpp": {
        "kind": "jsonl",
        "path": "/scratch/bche/cs433-base-selection-9796ab9/d14/nanochat/data/sft/mbpp",
    },
    "tinygsm": {
        "kind": "jsonl",
        "path": "/scratch/bche/cs433-base-selection-9796ab9/d14/nanochat/data/sft/tinygsm",
    },
    "metamathqa": {
        "kind": "jsonl",
        "path": "/scratch/bche/cs433-base-selection-9796ab9/d14/nanochat/data/sft/metamathqa",
    },
    "magicoder": {
        "kind": "jsonl",
        "path": "/scratch/bche/cs433-mbpp-lift-w37/magicoder-audit/data/sft/magicoder",
    },
    "rl_gsm8k": {
        "kind": "jsonl",
        "path": "/scratch/bche/cs433-rl-scout-f9839b8/nanochat/data/rl/gsm8k",
    },
    "rl_mbpp": {
        "kind": "jsonl",
        "path": "/scratch/bche/cs433-rl-scout-f9839b8/nanochat/data/rl/mbpp",
    },
    "rl_tinygsm": {
        "kind": "jsonl",
        "path": "/scratch/bche/cs433-rl-scout-f9839b8/nanochat/data/rl/tinygsm",
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="/scratch/bche/cs433-marin-integration-9796ab9/repo/data/val")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--only", default=None, help="comma-separated source names")
    args = parser.parse_args()

    suite_items = load_suite_items(args.suite)
    selected = list(DEFAULT_SOURCES.keys())
    if args.only:
        only_set = set(args.only.split(","))
        selected = [k for k in selected if k in only_set]

    results = {"suite_dir": args.suite, "suite_count": len(suite_items), "sources": {}}
    with Pool(processes=args.workers, initializer=_init_worker, initargs=(args.suite,)) as pool:
        for name in selected:
            results["sources"][name] = scan_source(name, DEFAULT_SOURCES[name], pool, suite_items)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
