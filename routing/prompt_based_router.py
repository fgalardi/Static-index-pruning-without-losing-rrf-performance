import pyterrier as pt

# vllm is imported lazily inside the properties below. It is a heavy,
# optional dependency needed by exactly one of the systems the evaluator
# compares, and importing it at module scope makes evaluator.py unusable on
# a machine without it -- even when the LLM router isn't being evaluated.

VALID_LABELS = ("semantic", "bm25")
# Used when the LLM returns something that isn't one of VALID_LABELS. Without
# a fallback the query would carry an unrecognised `route` value, get filtered
# out by BOTH retrieval branches, and silently vanish from the results.
DEFAULT_LABEL = "bm25"

PROMPT_TEMPLATE = """You are a classifier.

Return ONLY one word:
- semantic
- bm25

Query: {query}

Label:"""


class PromptBasedRouter:
    def __init__(self, model_path="./Qwen3-32B-AWQ", tensor_parallel_size=2, max_tokens=8):
        self.model_path = model_path
        self.tensor_parallel_size = tensor_parallel_size
        # "semantic"/"bm25" are NOT single tokens for Qwen's tokenizer
        # ("bm25" splits into something like "bm" + "25"), so max_tokens=1
        # would only ever return a truncated fragment that matches neither
        # label. A small budget plus _parse_label() below is what makes the
        # output usable.
        self.max_tokens = max_tokens
        self._llm = None
        self._sampling_params = None

    @property
    def llm(self):
        """Loaded on first use: instantiating this class shouldn't pull a 32B
        model onto the GPUs (evaluator.py builds all routers up front)."""
        if self._llm is None:
            from vllm import LLM
            self._llm = LLM(
                model=self.model_path,
                tensor_parallel_size=self.tensor_parallel_size,
                dtype="bfloat16"
            )
        return self._llm

    @property
    def sampling_params(self):
        if self._sampling_params is None:
            from vllm import SamplingParams
            self._sampling_params = SamplingParams(temperature=0, max_tokens=self.max_tokens)
        return self._sampling_params

    @staticmethod
    def _parse_label(text, default=DEFAULT_LABEL):
        """Maps free-form model output onto exactly one of VALID_LABELS.
        Handles casing, surrounding whitespace/punctuation and truncation."""
        t = text.strip().lower()
        if "semantic" in t or t.startswith("sem"):
            return "semantic"
        if "bm25" in t or t.startswith("bm"):
            return "bm25"
        return default

    def route(self, query):
        return self.route_batch([query])[0]

    def route_batch(self, queries):
        prompts = [PROMPT_TEMPLATE.format(query=q) for q in queries]
        outputs = self.llm.generate(prompts, self.sampling_params)
        return [self._parse_label(o.outputs[0].text) for o in outputs]

    def transformer(self):
        return pt.apply.generic(
            lambda df: df.assign(
                route=self.route_batch(df["query"].tolist())
            )
        )
