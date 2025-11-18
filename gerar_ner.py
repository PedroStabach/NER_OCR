import os
import fitz
import re
import json
import unicodedata
import spacy
import pytesseract
from PIL import Image
from io import BytesIO
from rapidfuzz import fuzz

# CONFIGURACAO
INPUT_FOLDER = r"C:\Users\pedro.a\Downloads\arquivos-treinamento"
OUTPUT_DATASET = "train.jsonl"

nlp = spacy.load("pt_core_news_sm")
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\pedro.a\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"


# -----------------------------------------------------
# NORMALIZAÇÃO
# -----------------------------------------------------
def normalize(t):
    t = unicodedata.normalize("NFD", t)
    t = t.encode("ascii", "ignore").decode("utf-8")
    t = re.sub(r"[^a-zA-Z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# -----------------------------------------------------
# EXTRAI MOTIVO + NOME CORRETAMENTE (corrigido)
# -----------------------------------------------------
def extract_nome_from_filename(fname):
    nome_arquivo = os.path.splitext(fname)[0].replace("(", "").replace(")", "")

    partes = nome_arquivo.split()

    padrao_data = re.compile(r"\d{1,2}-\d{1,2}-\d{4}")
    idx_data = None

    # encontra primeira data
    for i, p in enumerate(partes):
        if padrao_data.fullmatch(p):
            idx_data = i
            break

    if idx_data is None:
        return ""  # arquivo inválido

    # nome é tudo APÓS a data
    nome = " ".join(partes[idx_data + 1:]).strip().upper()

    return nome


# -----------------------------------------------------
# EXTRAI TEXTO COM OCR
# -----------------------------------------------------
def extract_text_robust(doc):
    text = ""
    for page in doc:
        txt = page.get_text("text")
        if txt.strip():
            text += txt + "\n"
        else:
            pix = page.get_pixmap(dpi=200)
            img = Image.open(BytesIO(pix.tobytes()))
            ocr_text = pytesseract.image_to_string(img, lang="por")
            text += ocr_text + "\n"
    return text


# -----------------------------------------------------
# BUSCA EXATA
# -----------------------------------------------------
def find_exact(text, nome):
    text_norm = text.upper()
    nome_norm = nome.upper()
    idx = text_norm.find(nome_norm)
    if idx == -1:
        return None
    return (idx, idx + len(nome_norm))


# -----------------------------------------------------
# BUSCA FUZZY
# -----------------------------------------------------
def find_fuzzy(text, nome_alvo):
    text_norm = normalize(text)
    palavras = text_norm.split()
    janela = 6

    alvo = normalize(nome_alvo).lower()

    melhor_score = 0
    melhor_start = 0
    melhor_end = 0

    for i in range(len(palavras) - janela):
        trecho = " ".join(palavras[i:i+janela]).lower()
        score = fuzz.token_sort_ratio(trecho, alvo)

        if score > melhor_score:
            melhor_score = score
            melhor_start = text_norm.lower().find(trecho)
            melhor_end = melhor_start + len(trecho)

    if melhor_score >= 70:
        return (melhor_start, melhor_end)

    return None


# -----------------------------------------------------
# BUSCA VIA SPACY
# -----------------------------------------------------
def find_spacy(text, nome_alvo):
    doc = nlp(text)
    alvo_norm = normalize(nome_alvo).lower()

    melhor_ent = None
    melhor_score = 0

    for ent in doc.ents:
        if ent.label_ == "PER":
            candidato = normalize(ent.text).lower()
            score = fuzz.token_sort_ratio(candidato, alvo_norm)
            if score > melhor_score:
                melhor_score = score
                melhor_ent = ent

    if melhor_ent and melhor_score >= 60:
        return (melhor_ent.start_char, melhor_ent.end_char)

    return None


# -----------------------------------------------------
# PROGRAMA PRINCIPAL
# -----------------------------------------------------
def main():
    dataset = []

    for file in os.listdir(INPUT_FOLDER):
        if not file.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(INPUT_FOLDER, file)
        nome = extract_nome_from_filename(file)

        if len(nome.split()) < 2:
            print(f"[ERRO] Nome inválido no arquivo: {file}")
            continue

        print(f"\n📄 Processando: {file}")
        print(f"   → Nome esperado: {nome}")

        try:
            doc = fitz.open(pdf_path)
            text = extract_text_robust(doc)
        except Exception as e:
            print(f"[ERRO] Falha ao ler {file}: {e}")
            continue

        # 1 — exata
        span = find_exact(text, nome)
        if span:
            print("   ✔ Match exato encontrado")
        else:
            print("   ❌ Match exato falhou")

        # 2 — fuzzy
        if not span:
            span = find_fuzzy(text, nome)
            if span:
                print("   ✔ Match fuzzy encontrado")
            else:
                print("   ❌ Fuzzy falhou")

        # 3 — spaCy
        if not span:
            span = find_spacy(text, nome)
            if span:
                print("   ✔ spaCy encontrou nome aproximado")
            else:
                print("   ❌ spaCy falhou")

        if not span:
            print(f"🚫 NADA encontrado → {file}")
            continue

        entry = {
            "text": text,
            "entities": [[span[0], span[1], "PER"]]
        }
        dataset.append(entry)

    with open(OUTPUT_DATASET, "w", encoding="utf-8") as f:
        for d in dataset:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"\n✅ Dataset gerado com {len(dataset)} exemplos em {OUTPUT_DATASET}")


if __name__ == "__main__":
    main()
