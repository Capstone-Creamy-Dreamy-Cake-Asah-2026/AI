import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Model E5 butuh awalan "passage: " untuk dokumen dan "query: " untuk pertanyaan.
MODEL = "intfloat/multilingual-e5-small"
# kedua path ada di sebelah file ini (tanda / = menyambung path)
CSV_PATH = Path(__file__).parent / "data.csv"
OUT = Path(__file__).parent / "index"


def item_text(row) -> str:
    # Varian/harga/porsi sama untuk satu label, jadi tidak di-embed; itu diurus skor di recommend().
    return f"{row['label']}. {row['deskripsi']}"


def main():
    df = pd.read_csv(CSV_PATH)
    df["varian"] = df["varian"].map(json.loads)  # string JSON -> list, agar items.json tidak perlu di-parse lagi
    texts = [item_text(r) for _, r in df.iterrows()]

    model = SentenceTransformer(MODEL)
    emb = model.encode(
        ["passage: " + t for t in texts],
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,  # agar dot product = cosine similarity
    ).astype("float32")

    OUT.mkdir(exist_ok=True)
    np.save(OUT / "embeddings.npy", emb)
    df.to_json(OUT / "items.json", orient="records", force_ascii=False, indent=2)
    print(f"Selesai: {len(df)} item -> {OUT}/")


if __name__ == "__main__":
    main()
