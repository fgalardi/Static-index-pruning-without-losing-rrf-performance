from transformers import AutoModel, AutoTokenizer
from sentence_transformers import SentenceTransformer





AutoTokenizer.from_pretrained(
    "sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco"
).save_pretrained("./tas-b")

AutoModel.from_pretrained(
    "sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco",
    revision="refs/pr/1"
).save_pretrained("./tas-b")




SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
).save("./all-MiniLM-L6-v2")



SentenceTransformer(
    "intfloat/e5-base-v2"
).save("./e5-base-v2")


