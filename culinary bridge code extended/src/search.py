import os
import json
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import calculate_taste, taste_map, df_final, cosine_sim

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(BASE_DIR, 'data', 'cleaned_mustika_rasa_full.json'), encoding='utf-8') as f:
    json_recipes = json.load(f)

# print(f"Total resep loaded: {len(json_recipes)}")
# print("Contoh title:", json_recipes[5]['title_original'])

def search_recipe(query):
    from input_parser import normalize_query

    # Normalisasi input user (ejaan lama → modern)
    query_normalized = normalize_query(query).upper()

    # Normalisasi juga judul di database untuk perbandingan
    results = []
    for recipe in json_recipes:
        title_normalized = normalize_query(recipe['title_original']).upper()
        if title_normalized == query_normalized:
            results.append(recipe)

    return results

def display_taste(recipe_id, ingredients_text):
    """
    Tampilkan dimensi rasa resep.
    """
    taste = calculate_taste(ingredients_text, recipe_id=recipe_id)
    print("\n🌶️  Dimensi Rasa:")
    for dim, score in taste.items():
        bar = "█" * int(score * 5)
        print(f"  {dim:<8}: {score:.2f}  {bar}")

def display_similar(recipe_id, top_n=5):
    """
    Tampilkan resep serupa berdasarkan TF-IDF cosine similarity.
    """
    idx_list = df_final[df_final['id'] == recipe_id].index.tolist()
    if not idx_list:
        print("\n⚠️  Resep tidak ditemukan di index similarity.")
        return

    idx = idx_list[0]
    scores = sorted(enumerate(cosine_sim[idx]), key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]

    print(f"\n🔍 Resep Serupa:")
    for i, score in scores:
        ref = df_final.iloc[i]
        region = ref['region'] if pd.notna(ref['region']) else '—'
        print(f"  - {ref['recipe_name']:<40} sim={score:.3f} | asal: {region}")

def display_recipe(recipe):
    """
    Tampilkan detail lengkap satu resep.
    """
    print("\n" + "="*50)
    print(f"  {recipe['title_original']}")
    print("="*50)
    print(f"  Asal Daerah : {recipe['region'] or '—'}")
    print(f"  Kategori    : {recipe['category'] or '—'}")

    # Bahan-bahan
    print("\n📋 Bahan-bahan:")
    for group in recipe['ingredient_groups']:
        # Tampilkan nama group kalau lebih dari satu group
        if len(recipe['ingredient_groups']) > 1:
            print(f"\n  [{group['group_name'].upper()}]")
        for ing in group['ingredients']:
            qty  = ing['quantity']
            unit = ing['unit'] or ''
            name = ing['item_normalized']

            if qty is not None:
                print(f"  - {name}: {qty} {unit.strip()}")
            else:
                print(f"  - {name}: secukupnya")

    # Instruksi
    print("\n📝 Cara Memasak:")
    for i, step in enumerate(recipe['instructions'], 1):
        print(f"  {i}. {step}")

        # Dimensi rasa
    ingredients_str = ' '.join([
        ing['item_normalized']
        for group in recipe['ingredient_groups']
        for ing in group['ingredients']
    ])
    display_taste(recipe['recipe_id'], ingredients_str)

    # Resep serupa
    display_similar(recipe['recipe_id'])



# UPDATE TEST
# if __name__ == "__main__":
#     results = search_recipe("ajam goreng")
#     print(f"Ditemukan: {len(results)} resep\n")
#     for r in results:
#         display_recipe(r)

if __name__ == "__main__":
    results = search_recipe("NASI GORENG")
    print(f"Ditemukan: {len(results)} resep")
    for r in results:
        print(f"  - {r['title_original']}")