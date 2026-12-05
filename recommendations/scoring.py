# Aturan murni untuk memilih varian dan menghitung skor budget/porsi (tanpa model).

# Bobot skor sengaja kecil: selisih similarity antar jenis kue cuma ~0.01-0.02,
# jadi bobot besar membuat budget/porsi mengalahkan desain yang diminta.
BONUS = 0.005
MAX_BUDGET_PENALTY = 0.02
PEOPLE_PENALTY = 0.02  # >= penalti budget maksimum: porsi kurang lebih buruk daripada sedikit lebih mahal


def people_range(estimasi: str) -> tuple[int, int]:
    """"8" -> (8, 8), "8-10" -> (8, 10)"""
    numbers = [int(n) for n in str(estimasi).split("-")]
    return numbers[0], numbers[-1]


def max_people(variant: dict) -> int:
    return people_range(variant["estimasi_orang"])[1]


def pick_variant(variants: list[dict], people: int | None) -> dict:
    """Varian termurah yang porsinya cukup; kalau tidak ada, varian dengan porsi terbesar."""
    if people is None:
        return min(variants, key=lambda v: v["harga"])

    big_enough = [v for v in variants if max_people(v) >= people]
    if big_enough:
        return min(big_enough, key=lambda v: v["harga"])
    return max(variants, key=max_people)


def fits_budget(price: int, budget: int | None, strict: bool) -> bool:
    if budget is None:
        return True
    if strict:
        return price < budget
    return price <= budget


def fits_people(variant: dict, people: int | None) -> bool:
    return people is None or max_people(variant) >= people


def budget_effect(price: int, budget: int, strict: bool) -> tuple[float, str]:
    """(perubahan skor, alasan) untuk satu harga terhadap budget."""
    if fits_budget(price, budget, strict):
        return BONUS, "masuk budget"
    if price == budget:  # hanya terjadi saat strict=True
        return 0.0, "di batas budget, harga bisa naik"

    over = (price - budget) / budget
    penalty = min(MAX_BUDGET_PENALTY, over * 0.05)  # makin mahal makin turun
    return -penalty, f"lebih mahal {over:.0%} dari budget"


def people_effect(variant: dict, people: int) -> tuple[float, str]:
    """(perubahan skor, alasan) untuk porsi varian terhadap jumlah orang."""
    low, high = people_range(variant["estimasi_orang"])
    if people > high:
        return -PEOPLE_PENALTY, "porsi kurang"
    if people >= low:
        return BONUS, "porsi pas"
    return BONUS, "porsi berlebih"  # bonus sama dengan pas, agar tidak kalah
