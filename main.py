import pandas as pd
df = pd.read_csv("kelulusan_mahasiswa.csv")
print(df.info())
print(df.head())

print(df.isnull().sum())
df = df.drop_duplicates()

import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(x=df['IPK'])
plt.title("Boxplot IPK")
plt.show()   

# === LANGKAH 4: EXPLORATORY DATA ANALYSIS (EDA) ===

# 1. Statistik Deskriptif
print("\n=== STATISTIK DESKRIPTIF ===")
print(df.describe())

# 2. Histogram Distribusi IPK
plt.figure(figsize=(6,4))
sns.histplot(df['IPK'], bins=5, kde=True)
plt.title("Distribusi IPK Mahasiswa")
plt.xlabel("IPK")
plt.ylabel("Frekuensi")
plt.show()

# 3. Scatterplot: IPK vs Waktu Belajar
plt.figure(figsize=(6,4))
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus')
plt.title("Hubungan IPK vs Waktu Belajar (Dilihat dari Status Kelulusan)")
plt.show()

# 4. Heatmap Korelasi Antar Fitur
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Korelasi Antar Variabel")
plt.show()

# === LANGKAH 5: FEATURE ENGINEERING ===

# 1. Membuat fitur rasio absensi terhadap total pertemuan (misal 14 kali pertemuan)
df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14

# 2. Membuat fitur interaksi antara IPK dan waktu belajar
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']

# 3. Simpan dataset baru yang sudah diproses
df.to_csv("processed_kelulusan.csv", index=False)

print("\n=== DATASET BARU DENGAN FITUR TAMBAHAN ===")
print(df.head())
print("\nFile processed_kelulusan.csv berhasil disimpan.")

# === LANGKAH 6: DATA SPLITTING SESUAI INSTRUKSI DOSEN (70% TRAIN, 15% VAL, 15% TEST) ===
from sklearn.model_selection import train_test_split

# Cek terlebih dahulu jumlah data
print("Jumlah data sebelum digandakan:", len(df))

# Gandakan dataset agar stratified split tidak error (karena data awal hanya 10 baris)
df = pd.concat([df] * 3, ignore_index=True)  # Gandakan 3x → dari 10 jadi 30 data

print("Jumlah data setelah digandakan:", len(df))
print("Distribusi kelas setelah digandakan:")
print(df['Lulus'].value_counts())  # Pastikan distribusi seimbang

# Pisahkan fitur dan target
X = df.drop('Lulus', axis=1)
y = df['Lulus']

# Pertama: Split 70% Train dan 30% (Val + Test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

# Kedua: Split 30% tadi menjadi 15% Val dan 15% Test (dibagi 50:50)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

# Tampilkan hasil
print("\n=== HASIL SPLIT DATA ===")
print("Train Set      :", X_train.shape)
print("Validation Set :", X_val.shape)
print("Test Set       :", X_test.shape)

# === SIMPAN DATASET SPLIT AGAR BISA DIPAKAI UNTUK MODELING (PILIHAN A) ===
X_train.to_csv("X_train.csv", index=False)
X_val.to_csv("X_val.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_val.to_csv("y_val.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("✅ Semua file CSV split telah disimpan di folder proyek!")

# === LANGKAH 2: BASELINE MODEL DENGAN PIPELINE ===
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

# Deteksi kolom numerik
num_cols = X_train.select_dtypes(include="number").columns

# Preprocessing Pipeline
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),  # Isi missing value jika ada
        ("sc", StandardScaler())                   # Standarisasi fitur
    ]), num_cols),
], remainder="drop")

# Model baseline Logistic Regression
logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
pipe_lr = Pipeline([("pre", pre), ("clf", logreg)])

# Training model baseline
pipe_lr.fit(X_train, y_train)

# Prediksi pada validation set
y_val_pred = pipe_lr.predict(X_val)

# Evaluasi baseline
print("\n=== BASELINE MODEL (Logistic Regression) ===")
print("F1 Score Validation (Macro):", f1_score(y_val, y_val_pred, average="macro"))
print("\n=== Classification Report Validation ===")
print(classification_report(y_val, y_val_pred, digits=3))

# === LANGKAH 3: MODEL ALTERNATIF (Random Forest) ===
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42
)

pipe_rf = Pipeline([("pre", pre), ("clf", rf)])
pipe_rf.fit(X_train, y_train)

y_val_rf = pipe_rf.predict(X_val)
print("\n=== RANDOM FOREST BASELINE ===")
print("RandomForest F1 Score Validation (Macro):", f1_score(y_val, y_val_rf, average="macro"))

# === LANGKAH 4: GRID SEARCH + CV ===
from sklearn.model_selection import StratifiedKFold, GridSearchCV

# Konfigurasi K-Fold dengan stratifikasi (agar distribusi 0/1 tetap seimbang di setiap fold)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Parameter yang ingin diuji di Grid Search
param = {
    "clf__max_depth": [None, 12, 20, 30],
    "clf__min_samples_split": [2, 5, 10]
}

gs = GridSearchCV(
    pipe_rf,
    param_grid=param,
    cv=skf,
    scoring="f1_macro",
    n_jobs=-1,      # gunakan semua core agar cepat
    verbose=1       # tampilkan progress saat tuning berjalan
)

print("\n=== GridSearchCV DIMULAI... ===")
gs.fit(X_train, y_train)

print("\n=== HASIL GRID SEARCH ===")
print("Best Params:", gs.best_params_)
print("Best Cross-Validation F1 Score:", gs.best_score_)

# Simpan model terbaik
best_rf = gs.best_estimator_

# Evaluasi di Validation Set
y_val_best = best_rf.predict(X_val)
print("\nBest RF F1 Score di Validation Set:", f1_score(y_val, y_val_best, average="macro"))

# === LANGKAH 5: EVALUASI DI TEST SET ===
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Prediksi di test set
y_test_pred = best_rf.predict(X_test)

# Hitung F1 Score
f1_test = f1_score(y_test, y_test_pred, average="macro")
print("\n=== EVALUASI DI TEST SET ===")
print("F1 Score (Test Set):", f1_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)
print("Confusion Matrix:\n", cm)

# Display Confusion Matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Tidak Lulus", "Lulus"])
disp.plot()

# === LANGKAH 6: SIMPAN MODEL ===
import joblib

# Pastikan final_model didefinisikan
final_model = best_rf  # gunakan model Random Forest terbaik dari tuning

# === SIMPAN MODEL ===
import joblib
joblib.dump(final_model, "model_kelulusan.pkl")
print("✅ Model tersimpan ke model_kelulusan.pkl")

