import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from build_embeddings import MODEL, OUT

# Dimuat sekali saat import, bukan tiap panggilan.
_model = SentenceTransformer(MODEL)
_emb = np.load(OUT / "embeddings.npy")
_items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))


def recommend(query: str, budget: float | None = None, people: int | None = None,
              top_k: int = 5) -> list[dict]:
    q = _model.encode(["query: " + query], normalize_embeddings=True)[0]
    sim = _emb @ q  # cosine similarity, -1..1

    results = []
    for item, s in zip(_items, sim):
        score, reasons = float(s), []

        price = item["harga_start"]
        if budget:
            if price <= budget:
                score += 0.05
                reasons.append("masuk budget")
            else:
                over = (price - budget) / budget
                score -= min(0.3, over)  # makin mahal makin turun
                reasons.append(f"lebih mahal {over:.0%} dari budget")

        if people:
            if people <= item["estimasi_orang"]:
                score += 0.05
                reasons.append("porsi pas")
            else:
                score -= 0.1
                reasons.append("porsi kurang")

        results.append({**item, "score": score, "similarity": float(s), "reasons": reasons})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    QUERY = "kue warna terang"
    BUDGET = 200000  # isi None kalau tidak dipakai
    PEOPLE = 6  # isi None kalau tidak dipakai
    TOP_K = 5
    for n, r in enumerate(recommend(QUERY, BUDGET, PEOPLE, TOP_K), 1):
        print(f"{n}. {r['label']}  (skor {r['score']:.3f}, mirip {r['similarity']:.3f})")
        print(f"   Harga mulai {r['harga_start']} | {r['estimasi_orang']} orang | varian: {r['varian']}")
        if r["reasons"]:
            print(f"   -> {', '.join(r['reasons'])}")
