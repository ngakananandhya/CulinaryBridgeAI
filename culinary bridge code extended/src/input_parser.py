import re
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

UNIT_TO_GRAM = {
    "kilogram": 1000, "kg": 1000,
    "gram": 1, "gr": 1, "g": 1, "ggm": 1,
    "ons": 100,
    "liter": 1000, "ml": 2, "milliliter": 1, "desiliter": 100,
    "gelas": 200, "glass": 200, "cangkir": 240, "cup": 240,
    "tjingkir": 200, "tjangkir": 200, "cangkir kecil": 120,
    "sendok makan": 15, "tablespoon": 15, "tbsp": 15,
    "sendok teh": 5, "teaspoon": 5, "tsp": 5,
    "sendok": 10, "sendok takar": 10,
    "kati": 625, "pon": 500,
    "buah": 50, "butir": 5, "biji": 5,
    "siung": 5, "lembar": 2, "helai": 2, "helaian": 2,
    "potong": 30, "iris": 10, "kerat": 10,
    "ruas": 10, "ruas jari": 10, "ruas sedang": 10,
    "batang": 20, "tangkai": 5, "ikat": 50,
    "ekor": 100, "mata": 5,
    "genggam": 30, "pucuk": 10,
}

# Unit kata tanpa nilai numerik
UNIT_KATA = {
    "secukupnya", "sedikit", "sesuai selera", "seperlunya",
    "menurut selera", "sck"
}

def parse_ingredient_input(raw_text):
    """
    Parse satu baris input bahan dari user.
    Contoh input:
      "gula merah 2 sendok makan"
      "2 sendok makan kecap manis"
      "kecap manis secukupnya"
      "ayam"
    Return: {"name": ..., "qty": ..., "unit": ...}
    """
    text = raw_text.strip().lower()

    # 1. Cari angka (int atau float)
    qty       = None
    qty_match = re.search(r'\b(\d+(?:[.,]\d+)?)\b', text)
    if qty_match:
        qty_str = qty_match.group(1).replace(',', '.')
        qty     = float(qty_str)
        # Hapus angka dari text
        text = text[:qty_match.start()] + text[qty_match.end():]
        text = text.strip()

    # 2. Cari unit — terpanjang dulu
    unit      = None
    all_units = sorted(
        list(UNIT_TO_GRAM.keys()) + list(UNIT_KATA),
        key=lambda x: len(x),
        reverse=True
    )
    for u in all_units:
        # Cek sebagai whole word agar 'g' tidak match 'bawang'
        pattern = r'\b' + re.escape(u) + r'\b'
        if re.search(pattern, text):
            unit = u
            text = re.sub(pattern, '', text).strip()
            break

    # 3. Sisanya adalah nama bahan
    name = ' '.join(text.split())

    return {
        "name": name,
        "qty":  qty,
        "unit": unit
    }


def parse_recipe_input(raw_input):
    """
    Parse seluruh input resep dari user.
    Input: string multi-bahan dipisah koma.
    Return: list of {"name", "qty", "unit"}
    """
    lines   = [l.strip() for l in raw_input.split(',') if l.strip()]
    results = []

    for line in lines:
        parsed = parse_ingredient_input(line)
        if parsed['name']:
            results.append(parsed)

    return results

# Kamus normalisasi ejaan lama (Van Ophuijsen) → ejaan modern
# Dibangun berdasarkan kata-kata nyata di dataset Mustika Rasa
EJAAN_MAP = {
    # Frekuensi tinggi
    "djagung":    "jagung",
    "sajur":      "sayur",
    "ajam":       "ayam",
    "katjang":    "kacang",
    "atjar":      "acar",
    "hidjau":     "hijau",
    "rudjak":     "rujak",
    "buntjis":    "buncis",
    "pentjok":    "pencok",
    "petjel":     "pecel",
    "ketjap":     "kecap",
    "tjah":       "cah",
    "djukut":     "jukut",
    "terantjam":  "terancan",
    "djenang":    "jenang",
    "bajam":      "bayam",
    "bidji":      "biji",
    "tjara":      "cara",
    "ritja":      "rica",
    "djalar":     "jalar",
    "djantung":   "jantung",
    "pepaja":     "pepaya",
    "djamur":     "jamur",
    "tjuka":      "cuka",
    "ontjom":     "oncom",
    "djipang":    "jipang",
    "tjampur":    "campur",
    "djadja":     "jaja",
    "kaju":       "kayu",
    "penju":      "penyu",
    "pandjang":   "panjang",
    "djengkol":   "jengkol",
    "djeruk":     "jeruk",
    "wadjik":     "wajik",
    "tjendol":    "cendol",
    "kantjah":    "kancah",
    "djakarta":   "jakarta",
    "ketjambah":  "kecambah",
    "taotjo":     "tauco",
    "widjen":     "wijen",
    "surabaja":   "surabaya",
    "peletjing":  "pelencing",
    "tjendawan":  "cendawan",
    "kentjur":    "kencur",
    "tjumi":      "cumi",
    "batjem":     "bacem",
    "badjak":     "bajak",
    "pletjong":   "plecong",
    "matjan":     "macan",
    "djahe":      "jahe",
    "djongkong":  "jongkong",
    "tjutjur":    "cucur",
    "tjoklat":    "coklat",
    "kedju":      "keju",
    "djeroan":    "jeroan",
    "kretjek":    "krecek",
    "atjeh":      "aceh",
    "tjirebon":   "cirebon",
    "minjak":     "minyak",
    "tautjo":     "tauco",
    "djambu":     "jambu",
    "djawa":      "jawa",
    "djae":       "jahe",
    "gadjah":     "gajah",
    "radjang":    "rajang",
    "radjungan":  "rajungan",
    "mudjair":    "mujair",
    "gedjrot":    "gejrot",
    "badjigur":   "bajigur",
    "tjakalang":  "cakalang",
    "papaja":     "pepaya",
    "sajuran":    "sayuran",
    "idjo":       "ijo",
    "tjereme":    "cerme",
    "serikaja":   "srikaya",
    "srikaja":    "srikaya",
    "tjengkir":   "cengkir",
    "tjeriping":  "ceriping",
    "tjelempungan": "celempungan",
    "tjemplon":   "cemplon",
    "tjenil":     "cenil",
    "tjimplung":  "cimplung",
    "tjotot":     "cotot",
    "tjukok":     "cucuk",
    "tjao":       "cao",
    "tjintjao":   "cincao",
    "patjar":     "pacar",
    "tjandil":    "candil",
    "djubleg":    "jubleg",
    "djadah":     "jadah",
    "sudji":      "suji",
    "kodja":      "koja",
    "tjoan":      "coan",
    "tjap":       "cap",
    "kuntji":     "kunci",
    "tjina":      "cina",
}


def normalize_query(query):
    """
    Normalisasi input user:
    1. Lowercase
    2. Strip whitespace
    3. Replace kata ejaan lama per kata (whole word match)
    """
    words = query.strip().lower().split()
    normalized = []
    for word in words:
        # Bersihkan tanda baca di sekitar kata
        clean = word.strip('()[].,!?')
        normalized.append(EJAAN_MAP.get(clean, clean))
    return ' '.join(normalized)


# TEST
if __name__ == "__main__":
    tests = [
        "ajam goreng",
        "sajur asam",
        "katjang hidjau",
        "rudjak buah",
        "petjel lele",
        "djagung manis",
        "ketjap manis",
        "AJAM BETUTU",
    ]
    print("=== TEST NORMALISASI EJAAN ===")
    for t in tests:
        print(f"  '{t}' → '{normalize_query(t)}'")


if __name__ == "__main__":
    tests = [
        'bawang merah',
        'bawang merah 5 buah',
        '200 gram santan',
        'garam secukupnya',
        'daun jeruk purut 3 lembar',
    ]
    for t in tests:
        result = parse_ingredient_input(t)
        print(f'  {t:<30} → name={result["name"]:<20} qty={str(result["qty"]):<8} unit={result["unit"]}')