import spacy
from spacy.tokens import DocBin
import json
import subprocess
import os

DATASET_FILE = "train.jsonl"
MODEL_OUTPUT = "output"
CONFIG_FILE = "config_filled.cfg"

def load_dataset():
    docs = []
    nlp = spacy.blank("pt")

    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            doc = nlp.make_doc(item["text"])
            ents = []

            for start, end, label in item["entities"]:
                span = doc.char_span(start, end, label=label)
                if span is not None:
                    ents.append(span)

            doc.ents = ents
            docs.append(doc)

    db = DocBin(store_user_data=True)
    for d in docs:
        db.add(d)

    return db

def main():
    print("📦 Convertendo JSONL → SPACY…")
    db = load_dataset()
    db.to_disk("train.spacy")

    if not os.path.exists(CONFIG_FILE):
        print(f"❌ Arquivo {CONFIG_FILE} não encontrado!")
        return
    
    print("🚀 Iniciando treinamento via spaCy CLI…")

    # CHAMADA OFICIAL PARA TREINAMENTO spaCy 3.7.x
    cmd = [
        "python", "-m", "spacy", "train",
        CONFIG_FILE,
        "--output", MODEL_OUTPUT,
        "--paths.train", "train.spacy",
        "--paths.dev", "train.spacy"   # pode usar dev separado se tiver
    ]

    subprocess.run(cmd)

    print("\n🎉 Treinamento concluído!")
    print("📁 Modelo salvo em:", MODEL_OUTPUT)

if __name__ == "__main__":
    main()
