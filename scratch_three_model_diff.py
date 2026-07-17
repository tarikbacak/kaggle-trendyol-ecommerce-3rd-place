"""gemma, xlmr (roberta) ve bertturk submission'larini karsilastirir,
uc modelin de hemfikir OLMADIGI satirlar icin query/urun ornekleri cikarir."""

import pandas as pd

gemma = pd.read_csv("data/gemma_labels.csv", dtype={"id": str, "prediction": "int64"})
gemma = gemma.rename(columns={"prediction": "gemma_pred"})

roberta = pd.read_csv("outputs/submission_exp01_xlmr.csv", dtype={"id": str, "prediction": "int64"})
roberta = roberta.rename(columns={"prediction": "roberta_pred"})

bert = pd.read_csv("outputs/submission_exp02_bertturk.csv", dtype={"id": str, "prediction": "int64"})
bert = bert.rename(columns={"prediction": "bert_pred"})

pairs = pd.read_csv("data/submission_pairs.csv", dtype=str)
terms = pd.read_csv("data/terms.csv", dtype=str)
items = pd.read_csv("data/items.csv", dtype=str)

df = pairs.merge(gemma, on="id", how="left").merge(roberta, on="id", how="left").merge(bert, on="id", how="left")
df = df.merge(terms[["term_id", "query"]], on="term_id", how="left")
df = df.merge(items[["item_id", "title", "category"]], on="item_id", how="left")

df["n_distinct"] = df[["gemma_pred", "roberta_pred", "bert_pred"]].nunique(axis=1)
all_agree = df[df["n_distinct"] == 1]
disagree = df[df["n_distinct"] > 1]

print(f"Toplam satır: {len(df):,}")
print(f"Üçü de hemfikir: {len(all_agree):,} ({len(all_agree)/len(df):.2%})")
print(f"En az biri farklı: {len(disagree):,} ({len(disagree)/len(df):.2%})")

# tam ucune de anlasamadigi (3 farkli deger olamaz cunku binary, ama en azindan
# birinin 1 birinin 0 dedigi ve geri kalaninin da karisik oldugu durumlar)
# ilginc olan: hicbiri ayni fikirde olmayan yok (binary oldugu icin en fazla 2 grup olur)
# o yuzden "tam anlasmazlik" = 1-2 boslugunda kalanlar (ornegin gemma=1,roberta=0,bert=1 gibi)
cols = ["id", "query", "title", "category", "gemma_pred", "roberta_pred", "bert_pred"]
disagree_out = disagree[cols].copy()
disagree_out.to_csv("outputs/three_model_disagreements.csv", index=False)
print(f"\nYazıldı: outputs/three_model_disagreements.csv ({len(disagree_out):,} satır)")

sample = disagree_out.sample(n=25, random_state=11)
pd.set_option("display.max_colwidth", 55)
pd.set_option("display.width", 220)
print("\n--- örnekler ---")
for _, r in sample.iterrows():
    print(f"query={r['query'][:32]:<32} | title={r['title'][:50]:<50} | gemma={r['gemma_pred']} roberta={r['roberta_pred']} bert={r['bert_pred']}")
