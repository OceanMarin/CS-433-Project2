# my_filters.py  — place in the repository ROOT (next to runs/, configs/, nanochat/).
#
# Rule-based SELECTION filters for SFT sources (CS-433 Project 2).
# - A filter returns True to KEEP a conversation, False to drop it. It may NOT change it (Rule 2).
# - Rule-based => ZERO data_flops (declare nothing). The pipeline records the filter in the manifest.
# - For SFT sources, BOTH `document` and `record` are {"messages": [...]} (see scripts/prepare_data.py: sft_parts).
#     * GSM8K assistant content is a LIST of parts: {"type": "python"|"python_output"|"text", "text": ...}
#     * tinygsm / mbpp / metamathqa / magicoder assistant content is a STRING (often a ```python ...``` block)
#     * smoltalk is multi-turn user/assistant strings
#
# These are STARTING POINTS to be tuned/validated in step A4 of the plan, not final thresholds.
# Build the same catalog dataset several times under different names, each with a different filter,
# then mix them at independent weights in --mixture.


def _assistant_messages(conv):
    return [m for m in conv["messages"] if m.get("role") == "assistant"]


def _code_body_lines(conv):
    """Non-blank, non-fence lines of the LAST assistant message (assumed to be the code)."""
    sol = conv["messages"][-1]["content"]
    if not isinstance(sol, str):
        return 999
    n = 0
    for line in sol.split("\n"):
        s = line.strip()
        if not s or s.startswith("```"):
            continue
        n += 1
    return n


# --- math -------------------------------------------------------------------

def gsm8k_few_steps(document, record):
    """Keep GSM8K problems with <= 2 calculator (python) tool calls: short reasoning chains,
    closer to gsm8k_easy (<= 2 calculation steps) and heavy on tool use."""
    calls = 0
    for m in _assistant_messages(document):
        c = m["content"]
        if isinstance(c, list):
            calls += sum(1 for p in c if isinstance(p, dict) and p.get("type") == "python")
    return calls <= 2


# --- code -------------------------------------------------------------------

def mbpp_short(document, record):
    """Keep MBPP train problems whose solution body is <= 5 non-blank lines.
    mbpp_easy is DEFINED as MBPP problems with a <= 3-line reference solution, so this
    aligns the training distribution with the test distribution (catalog-only, no test data)."""
    return _code_body_lines(document) <= 5


def tinygsm_short(document, record):
    """Keep TinyGSM solutions with a short program body (concise program-of-thought)."""
    return _code_body_lines(document) <= 8


def magicoder_short(document, record):
    """Keep Magicoder solutions with a short body, closer to the mbpp_easy distribution."""
    return _code_body_lines(document) <= 12