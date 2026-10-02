from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from huggingface_hub import snapshot_download



AutoTokenizer.from_pretrained(
    "openai-community/gpt2"
).save_pretrained("./gpt2")

AutoModelForCausalLM.from_pretrained(
    "openai-community/gpt2"
).save_pretrained("./gpt2")



AutoTokenizer.from_pretrained(
    "sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco"
).save_pretrained("./tas-b")

AutoModel.from_pretrained(
    "sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco",
    revision="refs/pr/1"
).save_pretrained("./tas-b")



AutoTokenizer.from_pretrained(
    "Vamsi/T5_Paraphrase_Paws"
).save_pretrained("./t5_paraphrase")

AutoModelForSeq2SeqLM.from_pretrained(
    "Vamsi/T5_Paraphrase_Paws"
).save_pretrained("./t5_paraphrase")



SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
).save("./all-MiniLM-L6-v2")



SentenceTransformer(
    "intfloat/e5-base-v2"
).save("./e5-base-v2")


id2label = {0: "bm25", 1: "semantic"}
label2id = {"bm25": 0, "semantic": 1}

AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased"
).save_pretrained("./distilbert-router-base")

AutoModelForSequenceClassification.from_pretrained(
    "distilbert/distilbert-base-uncased",
    num_labels=2,
    id2label=id2label,
    label2id=label2id
).save_pretrained("./distilbert-router-base")



snapshot_download(
    repo_id="Qwen/Qwen3-32B-AWQ",
    local_dir="./Qwen3-32B-AWQ"
)