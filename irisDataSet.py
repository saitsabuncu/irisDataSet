import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1️⃣ Veri seti
iris = sns.load_dataset("iris")
X = iris.drop("species", axis=1)
y = iris["species"]

# 2️⃣ Eğitim/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3️⃣ LDA modeli
lda = LinearDiscriminantAnalysis(n_components=2)
lda.fit(X_train, y_train)
y_pred = lda.predict(X_test)

# 4️⃣ Değerlendirme
print("Doğruluk:", round(accuracy_score(y_test, y_pred), 2))
print("\nSınıflandırma Raporu:\n", classification_report(y_test, y_pred))

# 5️⃣ LDA dönüşümü (veriyi 2D'ye indir)
X_lda = lda.transform(X)

# 6️⃣ Görselleştirme
plt.figure(figsize=(8,6))
sns.scatterplot(x=X_lda[:,0], y=X_lda[:,1], hue=y, palette="viridis", s=80, edgecolor="black")
plt.title("LDA - Iris Türlerinin Yeni Uzaydaki Ayrımı")
plt.xlabel("LD1 (en iyi ayıran eksen)")
plt.ylabel("LD2 (ikinci en iyi)")
plt.legend(title="Tür")
plt.show()

# 7️⃣ Yeni örnek tahmini (örnek sepal/petal değerleri)
new_flower = [[6.2, 3.1, 4.8, 1.4]]
pred = lda.predict(new_flower)[0]
print(f"Yeni çiçeğin tahmin edilen türü: {pred}")
"""
Doğruluk: 1.0

Sınıflandırma Raporu:
               precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        15
  versicolor       1.00      1.00      1.00        11
   virginica       1.00      1.00      1.00        12

    accuracy                           1.00        38
   macro avg       1.00      1.00      1.00        38
weighted avg       1.00      1.00      1.00        38

Yeni çiçeğin tahmin edilen türü: versicolor
"""
