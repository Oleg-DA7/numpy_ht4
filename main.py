import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import pairwise_distances

# 1, 2, 3, 4 Завантаження та ознайомлення з даними, створення DataFrame
data = load_breast_cancer()
print(data.DESCR)
print("Опис набору даних:")
df = pd.DataFrame(data.data, columns=data.feature_names)
print(df.describe())
print(df.head())
print(df.info())
df['target'] = data.target
pause = input("Натисніть Enter, щоб продовжити...")

# 5. Стандартизація даних
scaler = StandardScaler()
df.drop('target', axis=1, inplace=True) # Виключаємо target
scaled_data = scaler.fit_transform(df)  

df_scaled = pd.DataFrame(scaled_data, columns=df.columns)
df_scaled['target'] = data.target
print(df_scaled.head())

# 6. Побудова точкових діаграм
# Вибірка кількох ключових ознак для візуалізації
sample_features = ['mean radius', 'mean texture', 'mean perimeter', 'mean area']
sns.pairplot(df_scaled, hue='target', vars=sample_features, diag_kind='kde')
plt.suptitle('Pairplot for a subset of features', y = 1.02)
plt.show()

# 7. Обчислення матриць відстаней
# Використовуємо стандартизовані дані без target
metrics = ['cosine', 'euclidean', 'cityblock']
distance_matrices = {}

for metric in metrics:
    dist_matrix  = pairwise_distances(scaled_data, metric=metric)
    distance_matrices[metric] = dist_matrix

# 8. Візуалізація матриць відстаней
plt.figure(figsize=(15, 5))
for i, metric in enumerate(metrics, 1):
    plt.subplot(1, 3, i)
    sns.heatmap(distance_matrices[metric], cmap='viridis', cbar=True)
    plt.title(f'Heatmap: {metric}')
plt.tight_layout()
plt.show()

# 9. Висновок
print("""
Висновок:
- Набір даних Breast Cancer містить 569 зразків, 30 характеристик і бінарну цільову змінну (0 - злоякісна, 1 - доброякісна). 
- Матриця euclidean візуально схожа cityblock (Манхеттен), але значення відстаней будуть відрізнятися, 
      оскільки євклідова відстань вимірюється як "пряма лінія" між точками, тоді як відстань Манхеттена є сумою абсолютних різниць координат.
- Матриця cosine має іншу картину. Косинусна відстань вимірює кут між векторами і не залежить від їхньої величини (довжини). 
      Тому теплова карта виглядає по-іншому, демонструючи, що деякі зразки, які можуть бути "близькими" за євклідовою відстанню, 
      можуть мати значно інший кут, і навпаки.    
""")