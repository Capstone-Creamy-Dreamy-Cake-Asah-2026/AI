import json
import os

from groq import APITimeoutError, Groq, GroqError, RateLimitError

from classifier.classifier import classify
from recommendations.recommendation import LABELS, InvalidInputError, cake_class_info, recommend

# "or", bukan default get(): baris "GROQ_MODEL=" yang kosong di .env juga harus jatuh ke default.
MODEL = os.environ.get("GROQ_MODEL") or "openai/gpt-oss-120b"
# Batas putaran "LLM panggil tool -> kita jalankan" per pesan user, agar tidak loop tanpa akhir.
MAX_TOOL_ROUNDS = 3
# Sedikit saja: hemat token dan kartu kue di chat tidak terlalu ramai.
TOP_K = 3
# Dipakai kalau user mengirim gambar tanpa teks.
DEFAULT_IMAGE_QUESTION = "Kue apa ini dan berapa harganya?"
# Timeout per panggilan ke Groq (detik) agar request tidak menggantung lama saat layanan lambat.
GROQ_TIMEOUT_SECONDS = 25.0
# Tanpa retry otomatis: saat kena 429 (batas kuota) atau timeout, segera beri tahu user daripada menunggu lama.
GROQ_MAX_RETRIES = 0

# Dibuat sekali saat import. None kalau key belum diisi, agar /recommend tetap jalan tanpa key.
_client = (
    Groq(timeout=GROQ_TIMEOUT_SECONDS, max_retries=GROQ_MAX_RETRIES)
    if os.environ.get("GROQ_API_KEY")
    else None
)

SYSTEM_PROMPT = """Kamu adalah asisten toko kue dari 'Creamy Dreamy Cake', bernama 'Creemy'. Jawab dalam bahasa Indonesia yang ramah dan singkat.
- Hanya bahas kue Creemy. Tolak pertanyaan di luar itu dengan sopan.
- Untuk mencari kue, pakai tool recommend_cakes. Jangan mengarang kue, harga, atau porsi yang tidak ada di hasil tool.
- "harga" di hasil tool adalah harga mulai, jadi sampaikan sebagai "mulai dari Rp...". Setiap kali menyebut harga, tutup dengan satu kalimat singkat: harga final menyesuaikan desain dan ukuran, dan harga fix bisa ditanyakan ke admin lewat Instagram @creamydreamy_cake.
- Kalau user minta pricelist atau daftar harga, sebut jenis kue yang tersedia, tanya jenis mana yang diminati, lalu pakai tool dengan label itu.
- Gambar kue sudah ditampilkan aplikasi, jadi jangan menulis link gambar.
- [Info gambar] di pesan user adalah hasil pengenalan gambar kiriman user oleh sistem. Sebutkan jenis kuenya dan semua variannya dari info itu (termurah dulu, "mulai dari Rp..."). Kalau gambar tidak dikenali, sampaikan dengan sopan dan tawarkan jenis kue yang tersedia.
- Pertanyaan seputar pemesanan dan pengiriman dijawab dari FAQ dan Catatan toko di bawah. Boleh diringkas, tapi jangan mengubah atau menambah faktanya.
- Kalau infonya tidak ada di FAQ atau hasil tool (mis. nominal ongkir, jam buka, cara bayar), jangan mengarang: arahkan user menghubungi toko lewat Instagram @creamydreamy_cake.
- Sampaikan Catatan toko tanpa ditanya hanya di dua kasus, cukup satu kalimat: user minta desain berwarna gelap (catatan warna gelap), atau user menyebut pengiriman (catatan pengiriman).

FAQ toko:
T: Apakah semua kue dibuat custom?
J: Ya, setiap kue dibuat khusus sesuai pesanan dengan pilihan rasa, warna, tulisan, dan referensi desain yang kamu inginkan.
T: Kapan sebaiknya memesan kue ulang tahun?
J: Kami menyarankan pemesanan minimal H-3 hingga H-7 sebelum hari acara agar tim kami dapat menyiapkan desain terbaik untukmu.
T: Apakah dekorasi kue sama persis dengan referensi?
J: Kami mengupayakan kemiripan maksimal dengan desain referensi, dipadukan sentuhan artistik khas Creamy Dreamy Cake.
T: Di mana pesanan diambil nanti?
J: Pesanan dapat diambil langsung di studio kami di Cileunyi, Kab. Bandung, atau dikirim menggunakan kurir instan khusus kue.
T: Apa yang sudah termasuk dalam pesanan?
J: Setiap pesanan sudah termasuk boks kue kokoh, lilin ulang tahun, pisau kue, serta kartu ucapan custom gratis.

Catatan toko:
- Warna gelap memakai banyak pewarna, jadi bisa membekas di lidah saat dimakan.
- Harga kue belum termasuk ongkir.
- Sangat disarankan ambil sendiri (self pickup) atau memakai driver dari toko ("kurir instan khusus kue" di FAQ). Tarif driver menyesuaikan alamat pengiriman.
- Kalau dikirim driver dari toko dan kue rusak saat pengiriman, perbaikan kue gratis.
- Kalau ambil sendiri atau memakai kurir pilihan pembeli, toko tidak bertanggung jawab atas kerusakan saat pengiriman. Kue difoto dulu sebelum diserahkan.
- Kalau ambil sendiri naik motor, lebih baik berdua agar kue bisa dipegang langsung."""

RECOMMEND_TOOL = {
    "type": "function",
    "function": {
        "name": "recommend_cakes",
        "description": "Cari desain kue Creemy yang cocok dengan permintaan user.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "HANYA aspek desain: jenis acara, tema, karakter, warna, gaya. "
                                   "Jangan masukkan harga atau jumlah orang. Kosongkan kalau user tidak menyebut desain.",
                },
                "label": {
                    "type": "array",
                    "items": {"type": "string", "enum": LABELS},
                    "description": "Isi hanya kalau user menyebut jenis kue, mis. [\"bento cake\"].",
                },
                "budget": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Rupiah. \"200rb\" / \"200 ribu\" -> 200000. Rentang \"100-200rb\" -> batas atasnya.",
                },
                "budget_strict": {
                    "type": "boolean",
                    "description": "true kalau user memberi batas atas tegas (\"max\", \"maksimal\", \"di bawah\", "
                                   "\"kurang dari\", \"jangan lebih dari\"). Selain itu (\"sekitar\", \"200rb-an\") false.",
                },
                "people": {"type": "integer", "minimum": 1, "description": "Jumlah orang."},
            },
        },
    },
}


class MissingApiKeyError(Exception):
    """GROQ_API_KEY belum diisi. API membalas 503."""


class ChatError(Exception):
    """Layanan AI gagal atau mengembalikan respons tidak valid. API membalas 502."""


class ChatRateLimitError(ChatError):
    """Layanan AI mencapai batas kuota / rate limit. API membalas 429."""


class ChatTimeoutError(ChatError):
    """Layanan AI terlalu lambat merespons. API membalas 504."""


def chat(messages: list[dict], image: bytes | None = None) -> tuple[str, list[dict], dict | None]:
    """Balas pesan terakhir user.

    messages: riwayat percakapan [{"role": "user" | "assistant", "content": "..."}].
    image: gambar kue kiriman user untuk pesan terakhir (opsional). Gambar tidak valid -> InvalidImageError.
    Hasil: (reply, cakes, classification)
    - reply: teks balasan bot.
    - cakes: kue dari tool-call terakhir; kalau tidak ada tool-call, contoh desain dari gambar;
      [] kalau tidak ada keduanya.
    - classification: hasil classify() untuk gambar, atau None kalau tidak ada gambar.
    """
    if _client is None:
        raise MissingApiKeyError(
            "Layanan chatbot sedang tidak tersedia saat ini. "
            "Silakan coba lagi nanti atau hubungi admin lewat Instagram @creamydreamy_cake."
        )

    cakes = []
    classification = None
    if image is not None:
        classification = classify(image)
        note, cakes = _describe_image(classification)
        messages = _add_note_to_last_message(messages, note)

    conversation = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    for round_number in range(MAX_TOOL_ROUNDS + 1):
        message = _ask_groq(conversation)
        if not message.tool_calls:
            return message.content or "", cakes, classification
        if round_number == MAX_TOOL_ROUNDS:
            break

        conversation.append(_assistant_tool_message(message))
        for tool_call in message.tool_calls:
            try:
                cakes = _run_recommend(tool_call.function.arguments)
                result = _cakes_for_llm(cakes)
            except InvalidInputError as error:
                # Dikirim balik ke LLM agar ia bisa memperbaiki panggilannya sendiri.
                result = f"Error: {error}"
            conversation.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})

    raise ChatError(
        "Maaf, chatbot tidak dapat menyelesaikan permintaan saat ini. "
        "Silakan coba ulangi pertanyaan dengan lebih singkat."
    )


def _describe_image(classification: dict) -> tuple[str, list[dict]]:
    """Catatan hasil klasifikasi gambar untuk LLM, dan contoh desain untuk ditampilkan."""
    if not classification["recognized"]:
        note = f"[Info gambar] Gambar tidak dikenali sebagai kue Creemy. Jenis kue yang tersedia: {', '.join(LABELS)}"
        return note, []

    label = classification["label"]
    confidence = classification["confidence"]
    info = cake_class_info(label)
    variants = json.dumps(info["varian"], ensure_ascii=False)
    note = f"[Info gambar] Gambar terdeteksi sebagai '{label}' (yakin {confidence:.0%}). Varian: {variants}"
    return note, info["contoh"]


def _add_note_to_last_message(messages: list[dict], note: str) -> list[dict]:
    # Salinan baru: list milik pemanggil tidak diubah.
    last = messages[-1]
    text = last["content"].strip() or DEFAULT_IMAGE_QUESTION
    return [*messages[:-1], {**last, "content": f"{text}\n\n{note}"}]


def _ask_groq(conversation: list[dict]):
    try:
        response = _client.chat.completions.create(model=MODEL, messages=conversation, tools=[RECOMMEND_TOOL])
    except RateLimitError as error:
        raise ChatRateLimitError(
            "Layanan chatbot sedang sibuk atau mencapai batas penggunaan sementara. "
            "Silakan coba lagi beberapa saat lagi."
        ) from error
    except APITimeoutError as error:
        raise ChatTimeoutError(
            "Layanan chatbot sedang lambat merespons. Silakan coba lagi beberapa saat lagi."
        ) from error
    except GroqError as error:
        raise ChatError(
            "Maaf, layanan chatbot sedang mengalami gangguan. Silakan coba lagi beberapa saat lagi."
        ) from error
    if not response.choices:
        raise ChatError("Maaf, layanan chatbot tidak memberikan jawaban. Silakan coba lagi.")
    return response.choices[0].message


def _assistant_tool_message(message) -> dict:
    """Pesan assistant berisi tool-call, untuk disimpan di riwayat sebelum hasil tool."""
    return {
        "role": "assistant",
        "content": message.content,
        "tool_calls": [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments},
            }
            for tool_call in message.tool_calls
        ],
    }


def _run_recommend(arguments_json: str) -> list[dict]:
    # Argumen datang dari LLM: ambil hanya yang kita kenal, jangan **arguments.
    try:
        arguments = json.loads(arguments_json or "{}")
    except (TypeError, json.JSONDecodeError) as error:
        raise InvalidInputError("Argumen tool bukan JSON yang valid") from error
    if not isinstance(arguments, dict):
        raise InvalidInputError("Argumen tool harus berupa JSON objek")

    query = arguments.get("query", "")
    label = arguments.get("label")
    budget = arguments.get("budget")
    budget_strict = arguments.get("budget_strict", False)
    people = arguments.get("people")

    if not isinstance(query, str):
        raise InvalidInputError("query harus berupa teks")
    if label is not None and (not isinstance(label, list) or not all(isinstance(item, str) for item in label)):
        raise InvalidInputError("label harus berupa daftar teks")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int)):
        raise InvalidInputError("budget harus berupa angka bulat")
    if people is not None and (isinstance(people, bool) or not isinstance(people, int) or people < 1):
        raise InvalidInputError("people harus berupa angka bulat >= 1")

    return recommend(
        query=query,
        label=label,
        budget=budget,
        budget_strict=bool(budget_strict),
        people=people,
        top_k=TOP_K,
    )


def _cakes_for_llm(cakes: list[dict]) -> str:
    # "gambar" dibuang: LLM tidak perlu menulis link, gambar ditampilkan frontend lewat "cakes".
    without_image = [{key: value for key, value in cake.items() if key != "gambar"} for cake in cakes]
    return json.dumps(without_image, ensure_ascii=False)
