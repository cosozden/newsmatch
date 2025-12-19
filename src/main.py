from pathlib import Path
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity



# news.txt dosyasının yolunu tanımla
data_path = Path(__file__).parent.parent / "data" / "news.txt"

# Dosyayı oku
with open(data_path, "r", encoding="utf-8") as f:
    text = f.read()

# Boş satırlara göre haberleri ayır


# "HABER 1:" gibi başlıklara göre böl
parts = re.split(r"\bHABER\s+\d+\s*:\s*", text)
news_list = [p.strip() for p in parts if p.strip()]


# Kontrol amaçlı yazdır
print(f"Toplam haber sayısı: {len(news_list)}")
print("İlk haberin başlangıcı:")
print(news_list[0][:300])

# Embedding modelini yükle
model = SentenceTransformer("all-MiniLM-L6-v2")

# Haberleri vektörlere çevir
embeddings = model.encode(news_list)

# Kontrol: kaç haber, kaç boyut?
print("Embedding shape:", embeddings.shape)

# Cosine similarity matrisi
similarity_matrix = cosine_similarity(embeddings)

# En benzer haber çiftlerini bul
pairs = []

n = len(news_list)
for i in range(n):
    for j in range(i + 1, n):  # kendisiyle karşılaştırma yok
        score = similarity_matrix[i][j]
        pairs.append((i, j, score))

# Benzerliğe göre sırala 
pairs.sort(key=lambda x: x[2], reverse=True)

# İlk 3 en benzer çifti yazdır
print("\nEn benzer haber çiftleri:\n")
for i, j, score in pairs[:3]:
    print(f"Haber {i+1} ↔ Haber {j+1} | Benzerlik: {score:.3f}")

