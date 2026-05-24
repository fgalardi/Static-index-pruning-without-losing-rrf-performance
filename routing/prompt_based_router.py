from vllm import LLM, SamplingParams


class PromptBasedRouter:
    def __init__(self):
        self.llm = LLM(
            model="./Qwen3-32B-AWQ",
            tensor_parallel_size=2,
            dtype="bfloat16"
        )
        self.sampling_params = SamplingParams(
            temperature=0,
            max_tokens=1
        )
    def route(self, query):
        prompt = f"""
        You are a classifier.

        Return ONLY one word:
        - semantic
        - bm25

        Query: {query}

        Label:
        """
        outputs = self.llm.generate(
            [prompt],
            self.sampling_params
        )
        label = outputs[0].outputs[0].text.strip()
        return label

    def route_batch(self, queries):
        prompts = [f"""
        You are a classifier.

        Return ONLY one word:
        - semantic
        - bm25

        Query: {query}

        Label:
        """ for query in queries]
        outputs = self.llm.generate(
            prompts,
            self.sampling_params
        )
        labels = [output.outputs[0].text.strip() for output in outputs]
        return labels
    
    def transformer(self):
        return pt.apply.generic(
            lambda df: df.assign(
                route = self.route_batch(df["query"].tolist())
            )
        )