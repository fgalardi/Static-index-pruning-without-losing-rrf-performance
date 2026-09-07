"""
The T5 paraphraser, on its own so it can be imported without the rest of
the feature stack.

data/feature_extractor.py loads spacy, GPT-2, SBERT *and* the paraphraser
at module level. label_generator needs only the paraphraser, and importing
feature_extractor to get it would pull three more models into memory --
which, on a single GPU, competes for VRAM with the dense index the
labelling run is already using. Same reasoning that keeps
data/feature_groups.py separate from feature_extractor.

The prompt and the generation parameters are deliberately identical to
feature_extractor.paraphrase_batch, so the variants used for labelling come
from the same distribution as the ones the embedding_variance feature is
computed on.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_PATH = "./t5_paraphrase"
TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Loaded on first use, not at import: label_generator imports this module
# unconditionally, but the rank and ndcg labelling modes never call it and
# shouldn't pay for a model they don't use.
_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(TORCH_DEVICE).eval()
    return _tokenizer, _model


def paraphrase_batch(sentences, n=5):
    """:return: list (one entry per input) of lists of n paraphrases."""
    tokenizer, model = _load()
    prompts = ["paraphrase: " + str(s) + " </s>" for s in sentences]
    enc = tokenizer(prompts, return_tensors="pt", padding=True,
                    truncation=True, max_length=256)
    enc = {k: v.to(TORCH_DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc,
                             max_length=256,
                             do_sample=True,
                             top_k=120,
                             top_p=0.95,
                             num_return_sequences=n)
    # generate() returns batch_size * n sequences, grouped by input: the
    # first n belong to sentences[0], the next n to sentences[1], and so on.
    texts = tokenizer.batch_decode(out, skip_special_tokens=True)
    return [texts[i * n:(i + 1) * n] for i in range(len(prompts))]
