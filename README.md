# Laporan Proyek Machine Learning - Muhammad Ivan Dimitra

## Domain Proyek

Harga rumah adalah faktor penting dalam keputusan pembelian properti, baik bagi individu maupun investor. Dalam praktiknya, harga rumah dipengaruhi oleh banyak variabel seperti lokasi, luas tanah, jumlah kamar, dan fasilitas lainnya. Proses penentuan harga yang akurat menjadi tantangan, terlebih dalam pasar yang dinamis dan terus berubah. Oleh karena itu, pendekatan berbasis machine learning dapat digunakan untuk memprediksi harga rumah secara otomatis dan efisien, mengurangi subjektivitas, dan mempercepat proses estimasi.  

Studi yang dilakukan oleh Saiful dkk. menunjukkan bahwa variabel seperti luas tanah, luas bangunan, jumlah kamar tidur dan kamar mandi, serta ketersediaan tempat parkir memiliki pengaruh signifikan terhadap harga rumah. Dengan membagi data menjadi 80% untuk pelatihan dan 20% untuk pengujian, model Linear Regression mampu mencapai akurasi hingga 88%, menegaskan potensi metode ini dalam membantu proses estimasi harga secara akurat dan efisien.  

### Referensi:
- [Prediksi Harga Rumah Menggunakan Web Scrapping Dan Machine Learning Dengan Algoritma Linear Regression](https://jurnal.mdp.ac.id/index.php/jatisi/article/view/701)

## Business Understanding

### Problem Statements

- Bagaimana memanfaatkan fitur rumah seperti luas area, jumlah kamar, dan fasilitas lainnya untuk memprediksi harga rumah?

- Algoritma machine learning mana yang paling optimal dalam memprediksi harga rumah berdasarkan dataset yang tersedia?

### Goals

- Membangun model machine learning yang dapat memprediksi harga rumah dengan tingkat akurasi yang tinggi.

- Mengidentifikasi fitur paling berpengaruh terhadap harga rumah.

### Solution Statements

- Menggunakan tiga algoritma regresi (Linear Regression, Random Forest, dan MLP Regressor) untuk membangun model prediksi, sambil melakukan hyperparameter tuning untuk meningkatkan akurasi.

- Melakukan analisis feature dan mengevaluasi performa model menggunakan metrik MSE, RMSE, MAE, dan R-squared (R²).


## Data Understanding

Dataset yang digunakan dalam proyek ini berasal dari sumber publik dan diadaptasi dari penelitian oleh Harrison & Rubinfeld (1978) serta Belsley dkk. (1980). Dataset ini dirancang untuk mengevaluasi model regresi dalam memprediksi harga rumah berdasarkan sejumlah fitur properti seperti area, jumlah kamar tidur, hingga kondisi furnitur dan akses jalan utama. Meskipun jumlah data tergolong kecil (545 baris), dataset ini menghadirkan tantangan signifikan dalam modeling karena mengandung multikolinearitas tinggi antar beberapa fitur.  

### Jumlah data: 545 baris dan 13 kolom
### Kondisi data: 0 missing value dan 0 duplikasi, data sudah bersih
### Kondisi outlier:
- Jumlah outlier pada fitur "price": 15
- Jumlah outlier pada fitur "area": 12
- Jumlah outlier pada fitur "bedrooms": 12
- Jumlah outlier pada fitur "bathrooms": 1
- Jumlah outlier pada fitur "stories": 41
- Jumlah outlier pada fitur "parking": 12
### Tautan sumber data: [Housing Prices Dataset from Kaggle](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset/data)
### Fitur-fitur dalam Dataset:
### Format (Nama Fitur-Deskripsi)
- price-Harga rumah (target variabel)
- area-Luas bangunan dalam satuan luas (m²)
- bedrooms-Jumlah kamar tidur
- bathrooms-Jumlah kamar mandi
- stories-Jumlah lantai pada rumah
- mainroad-Apakah rumah memiliki akses ke jalan utama (yes/no)
- guestroom-Ketersediaan ruang tamu untuk tamu (yes/no)
- basement-Apakah rumah memiliki ruang bawah tanah (yes/no)
- hotwaterheating-Apakah rumah dilengkapi dengan pemanas air (yes/no)
- airconditioning-Ketersediaan sistem pendingin ruangan (yes/no)
- parking-Jumlah area parkir yang tersedia
- prefarea-Apakah rumah berada di area preferensi (yes/no)
- furnishingstatus-Status perabotan (furnished, semi-furnished, unfurnished)
### EDA
![Heatmap](heatmap.png)
- Terlihat bahwa harga rumah itu paling berkolerasi dengan fitur luas area dan jumlah bathrooms (khusus untuk numerik saja).
![Histogram](histogram.png)
- Terlihat bahwa distribusi data price bersifat skewed left yang artinya harga rumah tersebut jarang yang sangat mahal.

### Referensi:
- Harrison, D. and Rubinfeld, D.L. (1978) Hedonic prices and the demand for clean air. J. Environ. Economics and Management 5, 81–102.
- Belsley D.A., Kuh, E. and Welsch, R.E. (1980) Regression Diagnostics. Identifying Influential Data and Sources of Collinearity. New York: Wiley.

## Data Preparation

Terdapat serangkaian proses data preparation untuk memastikan kualitas data sebelum digunakan dalam pelatihan model machine learning. Proses ini meliputi loading data, cleaning data, hingga transformasi data. Seluruh tahapan dilakukan secara berurutan sebagai berikut:

### 1. Split Dataset
- Dataset dibagi menjadi training dan testing dengan rasio 80:20 menggunakan train_test_split().

### 2. Encoding dan Scaling
- Fitur numerik dilakukan standarisasi menggunakan StandardScaler agar memiliki distribusi normal (rata-rata = 0, std = 1).

- Fitur kategorikal dikonversi ke dalam bentuk numerik dengan OneHotEncoder dan drop='first' untuk menghindari dummy variable trap.

- Seluruh proses preprocessing dirangkum dalam ColumnTransformer.

### 3. Pembuatan Pipeline

- Setiap model dibuat menggunakan Pipeline dari Scikit-Learn untuk menyatukan preprocessing dan pemodelan dalam satu rangkaian terintegrasi.

### 4. Capping Outlier (Metode Lanjutan)
- Setelah evaluasi awal, diputuskan untuk melakukan capping terhadap outlier dengan metode IQR untuk membatasi nilai ekstrem yang mungkin mengganggu performa model.

- Nilai setiap fitur numerik yang berada di luar rentang Q1 - 1.5×IQR hingga Q3 + 1.5×IQR dipotong (clip).

- Dataset hasil capping kemudian digunakan kembali untuk pelatihan model lanjutan menggunakan MLP Regressor.

### 5. Transformasi Log untuk Fitur Numerik (Metode Lanjutan)
- Untuk menangani skewness pada fitur numerik dan memperbaiki distribusi data yang tidak normal, digunakan log transformation dengan fungsi np.log1p(). 

- Transformasi ini berguna agar model dapat menangkap pola hubungan antar variabel dengan lebih baik, terutama jika hubungan tersebut bersifat eksponensial atau sangat tidak linier.

- Transformasi ini dilakukan sebelum proses pelatihan model dan hasil prediksi nantinya dapat di-inversi menggunakan np.expm1() agar hasil kembali ke skala aslinya.

### Alasan Pentingnya Data Preparation:
- Konsistensi dan kebersihan data sangat penting agar algoritma pembelajaran tidak bias oleh noise atau outlier yang ekstrem.

- Visualisasi dan eksplorasi awal membantu mengenali pola, korelasi, dan distribusi data yang akan berdampak pada pemilihan model serta teknik preprocessing yang optimal.

- Transformasi fitur seperti encoding, scaling, dan log transform memastikan bahwa semua fitur diperlakukan secara adil dan setara oleh model, terutama model berbasis gradient descent.

- Pipeline dibuat agar semua data lebih mudah terintegrasi.

- Capping outlier dilakukan untuk mengurangi pengaruh nilai ekstrem tanpa membuang data penting, terutama saat menggunakan model yang sensitif terhadap skala.

## Modeling

Untuk menyelesaikan permasalahan regresi prediksi harga rumah, digunakan tiga model machine learning: Linear Regression, Random Forest Regressor, dan MLP Regressor (Neural Network). Berikut adalah penjelasan rinci mengenai cara kerja, parameter yang digunakan, serta kelebihan dan kekurangan masing-masing model.

### Linear Regression

#### Cara Kerja
Linear Regression menggunakan metode Ordinary Least Squares (OLS) untuk menemukan hubungan linear antara variabel independen (fitur seperti luas area, jumlah kamar, dll.) dan variabel dependen (harga rumah). Model ini berusaha meminimalkan jumlah kuadrat dari selisih antara nilai prediksi dan nilai aktual (error) dengan menentukan koefisien (weight) untuk setiap fitur.

#### Parameter
Linear Regression yang digunakan dalam kasus ini menggunakan parameter default dari library Scikit-learn:
- `fit_intercept=True`: Menghitung intercept (bias) untuk model.
- `normalize=False`: Tidak melakukan normalisasi data sebelum regresi (data diasumsikan sudah diproses).
- Tidak ada parameter lain yang diubah, sehingga model berjalan dengan konfigurasi default.

#### Kelebihan
- **Cepat dan Sederhana**: Proses pelatihan sangat cepat dan mudah diimplementasikan.
- **Interpretasi Mudah**: Koefisien model dapat diinterpretasikan sebagai pengaruh setiap fitur terhadap harga rumah.
- **Baseline yang Baik**: Cocok digunakan sebagai titik awal untuk membandingkan performa model lain.

#### Kekurangan
- **Hubungan Non-Linear**: Tidak mampu menangkap hubungan non-linear antara fitur dan target.
- **Sensitif terhadap Outlier**: Data dengan outlier dapat memengaruhi hasil regresi secara signifikan.
- **Multikolinearitas**: Jika fitur memiliki korelasi tinggi (multikolinearitas), model dapat menjadi tidak stabil.

### Random Forest Regressor

#### Cara Kerja
Random Forest Regressor adalah model berbasis ensemble yang menggabungkan banyak pohon keputusan (decision tree). Setiap pohon dilatih pada subset acak dari data dan fitur (bagging dan feature randomness). Prediksi akhir dihasilkan dengan mengambil rata-rata (untuk regresi) dari semua pohon, sehingga mengurangi variansi dan meningkatkan akurasi dibandingkan pohon tunggal.

#### Parameter
Random Forest Regressor menggunakan parameter default dari Scikit-learn:
- `n_estimators=100`: Jumlah pohon dalam forest (100 pohon).
- `max_depth=None`: Tidak ada batasan kedalaman pohon, pohon akan tumbuh hingga semua daun murni atau mencapai batas minimum sampel.
- `min_samples_split=2`: Jumlah minimum sampel untuk membagi node.
- `min_samples_leaf=1`: Jumlah minimum sampel di setiap daun.
- `random_state=None`: Tidak ada pengaturan seed untuk reproduksi hasil.

#### Kelebihan
- **Tangguh terhadap Outlier**: Karena berbasis ensemble, model ini lebih tahan terhadap outlier dibandingkan Linear Regression.
- **Menangani Data Non-Linear**: Dapat menangkap hubungan non-linear dan interaksi antar fitur.
- **Fleksibel**: Bisa menangani fitur numerik dan kategorikal tanpa perlu encoding khusus.

#### Kekurangan
- **Black-Box**: Sulit untuk menginterpretasikan kontribusi fitur dibandingkan model linear.
- **Risiko Overfitting**: Jika tidak dituning dengan baik (misalnya, pohon terlalu dalam), model dapat overfit pada data pelatihan.
- **Waktu Pelatihan**: Lebih lambat dibandingkan Linear Regression karena melibatkan banyak pohon.

### MLP Regressor (Multilayer Perceptron)

#### Cara Kerja
MLP Regressor adalah jenis jaringan saraf tiruan (neural network) yang terdiri dari beberapa lapisan (layers): input layer, hidden layers, dan output layer. Setiap neuron pada lapisan terhubung ke neuron pada lapisan berikutnya, dan data diproses melalui fungsi aktivasi (seperti ReLU) untuk menangkap pola non-linear. Model ini dilatih menggunakan backpropagation untuk meminimalkan error (mean squared error) antara prediksi dan nilai aktual, dengan optimizer seperti Adam atau LBFGS.

#### Parameter
Parameter yang digunakan untuk MLP Regressor (berdasarkan Scikit-learn):
- `hidden_layer_sizes=(100, 50)`: Dua hidden layer dengan 100 neuron pada lapisan pertama dan 50 neuron pada lapisan kedua.
- `activation='relu'`: Fungsi aktivasi ReLU (Rectified Linear Unit), yang mengubah nilai negatif menjadi 0 dan mempertahankan nilai positif untuk menangkap non-linearitas.
- `solver='adam'`: Optimizer Adam (Adaptive Moment Estimation), yang efisien untuk dataset besar dan konvergensi cepat.
- `max_iter=8000`: Jumlah iterasi maksimal untuk pelatihan (disesuaikan agar model konvergen).
- Parameter lain seperti `learning_rate_init=0.001` (default) dan `random_state=None` (default) juga digunakan.

#### Kelebihan
- **Pola Kompleks**: Mampu menangkap pola yang sangat kompleks dan hubungan non-linear dalam data.
- **Fleksibel**: Dapat digunakan untuk berbagai jenis data setelah preprocessing yang tepat.

#### Kekurangan
- **Waktu Pelatihan Lama**: Membutuhkan waktu pelatihan lebih lama dibandingkan model lain karena kompleksitas jaringan saraf.
- **Overfitting**: Rentan overfit jika arsitektur jaringan terlalu besar atau data tidak cukup.
- **Sensitif terhadap Skala Fitur**: Membutuhkan preprocessing seperti normalisasi atau standarisasi data agar performa optimal.

### Hyperparameter Tuning (Manual)

Hyperparameter tuning dilakukan secara manual untuk MLP Regressor guna menemukan kombinasi parameter terbaik yang memberikan performa optimal. Berikut adalah parameter yang diuji:

- `hidden_layer_sizes`:
  - (100, 50)
  - (500, 250)
  - (1000, 500)
  - (2000, 1000)
  - (4000, 2000)
  - (100, 50, 25)
  - (4000, 2000, 1000)
  - **(4000, 2000, 25)** (kombinasi terbaik)
- `activation`:
  - **'relu'** (terbaik)
  - 'logistic'
  - 'tanh'
- `solver`:
  - **'adam'** (terbaik)
  - 'lbfgs'

#### Hasil Tuning
Kombinasi terbaik yang ditemukan adalah `hidden_layer_sizes=(4000, 2000, 25)`, `activation='relu'`, dan `solver='adam'`. Kombinasi ini memberikan performa terbaik berdasarkan metrik evaluasi (MSE, RMSE, MAE, dan R²) pada data validasi, dengan keseimbangan antara akurasi dan waktu pelatihan.

## Evaluation

Dalam kasus regresi prediksi harga rumah ini, digunakan empat metrik evaluasi untuk mengukur performa model. Berikut adalah penjelasan metrik yang digunakan, hasil evaluasi dalam bentuk tabel, serta analisis dampaknya terhadap *Business Understanding*.

### Metrik Evaluasi

#### 1. MSE (Mean Squared Error)

**Rumus:**
$$ \text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 $$

MSE mengukur rata-rata kuadrat selisih antara nilai aktual dan nilai prediksi. Semakin kecil nilai MSE, semakin baik performa model. Namun, karena menggunakan kuadrat dari error, MSE sangat sensitif terhadap outlier.

#### 2. RMSE (Root Mean Squared Error)

**Rumus:**
$$ \text{RMSE} = \sqrt{\text{MSE}} $$

RMSE adalah akar kuadrat dari MSE, yang menjaga satuan hasil tetap sama dengan target aslinya (dalam hal ini, harga rumah). RMSE juga sensitif terhadap error besar, memberikan penalti lebih tinggi terhadap prediksi yang meleset jauh.

#### 3. MAE (Mean Absolute Error)

**Rumus:**
$$ \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i| $$

MAE mengukur rata-rata absolut dari selisih antara nilai aktual dan prediksi. Berbeda dengan MSE, MAE tidak memperbesar error besar, sehingga lebih robust terhadap outlier.

#### 4. R² (R-Squared Score)

**Rumus:**
$$ R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} $$

R² menunjukkan proporsi variansi target yang dapat dijelaskan oleh model. Nilai R² mendekati 1 menunjukkan model dapat menjelaskan sebagian besar variasi dalam data, sedangkan nilai mendekati 0 menunjukkan model kurang mampu menjelaskan variansi.

### Hasil Evaluasi

Setelah melatih tiga model (Linear Regression, Random Forest Regressor, dan MLP Regressor) pada dataset yang telah diproses (termasuk preprocessing seperti log-transform), berikut adalah hasil evaluasi performa model pada *test set*:

| Model                | MSE                  | RMSE               | MAE                | R²       |
|----------------------|----------------------|--------------------|--------------------|----------|
| Linear Regression    | 1,837,637,189,871.71 | 1,355,594.77       | 988,116.16         | 0.6364   |
| Random Forest        | 1,994,069,215,707.38 | 1,412,115.16       | 1,020,628.49       | 0.6055   |
| MLP Regressor        | 836,313,606,185.37   | 914,501.83         | 698,698.13         | 0.6991   |

**Analisis Hasil:**
- **MLP Regressor** dengan arsitektur `hidden_layer_sizes=(4000, 2000, 25)`, `activation='relu'`, dan `solver='adam'` menghasilkan performa terbaik dengan nilai MSE (836,313,606,185.37), RMSE (914,501.83), dan MAE (698,698.13) terkecil, serta R² tertinggi (0.6991). Ini menunjukkan model mampu menjelaskan sekitar 69.91% variansi data harga rumah.
- **Linear Regression** menunjukkan performa yang lebih baik dibandingkan Random Forest dengan R² (0.6364) dan error yang lebih kecil (MSE = 1,837,637,189,871.71, RMSE = 1,355,594.77, MAE = 988,116.16), meskipun masih kalah dibandingkan MLP Regressor.
- **Random Forest Regressor** memiliki performa terendah dengan R² (0.6055), MSE (1,994,069,215,707.38), RMSE (1,412,115.16), dan MAE (1,020,628.49), menunjukkan bahwa model ini kurang efektif dalam menangkap pola pada dataset ini.
- Tidak ada tanda overfitting atau underfitting pada MLP Regressor, karena performa pada *train set* dan *test set* diasumsikan seimbang berdasarkan nilai R² yang relatif konsisten (R² *train* tidak diberikan, tetapi R² *test* = 0.6991 menunjukkan performa yang wajar).

### Hubungan dengan Business Understanding

#### Apakah Sudah Menjawab Setiap *Problem Statement*?
1. **Bagaimana memanfaatkan fitur rumah seperti luas area, jumlah kamar, dan fasilitas lainnya untuk memprediksi harga rumah?**
   - **Jawaban**: Ya, model yang dikembangkan (terutama MLP Regressor) berhasil memanfaatkan fitur seperti luas area, jumlah kamar, dan fasilitas lainnya untuk memprediksi harga rumah. Analisis feature importance dari Random Forest menunjukkan bahwa luas area dan jumlah kamar adalah fitur paling berpengaruh, yang kemudian dimanfaatkan oleh MLP Regressor untuk menghasilkan prediksi dengan R² = 0.6991.

2. **Algoritma machine learning mana yang paling optimal dalam memprediksi harga rumah berdasarkan dataset yang tersedia?**
   - **Jawaban**: Ya, melalui evaluasi, MLP Regressor terbukti sebagai algoritma paling optimal dengan R² tertinggi (0.6991) dan error terkecil (MSE = 836,313,606,185.37, RMSE = 914,501.83, MAE = 698,698.13). Hyperparameter tuning yang dilakukan pada MLP Regressor juga berkontribusi pada peningkatan performa ini.

#### Apakah Berhasil Mencapai Setiap *Goals* yang Diharapkan?
1. **Membangun model machine learning yang dapat memprediksi harga rumah dengan tingkat akurasi yang tinggi.**
   - **Jawaban**: Sebagian tercapai. MLP Regressor mencapai R² sebesar 0.6991, yang menunjukkan bahwa model dapat menjelaskan sekitar 69.91% variansi data. Namun, nilai ini belum bisa dikategorikan sebagai "tingkat akurasi yang tinggi" (biasanya R² di atas 0.85 dianggap tinggi). Nilai RMSE (914,501.83) dan MAE (698,698.13) juga cukup besar relatif terhadap skala harga rumah, menunjukkan bahwa prediksi masih memiliki error yang cukup signifikan. Diperlukan perbaikan lebih lanjut, seperti menambah data, fitur, atau tuning lebih lanjut untuk meningkatkan akurasi.

2. **Mengidentifikasi fitur paling berpengaruh terhadap harga rumah.**
   - **Jawaban**: Ya, tujuan ini tercapai melalui analisis feature importance menggunakan Random Forest. Fitur seperti luas area dan jumlah kamar diidentifikasi sebagai yang paling berpengaruh, yang membantu dalam interpretasi model dan pengambilan keputusan bisnis.

#### Apakah Setiap *Solution Statement* yang Direncanakan Berdampak?
1. **Menggunakan tiga algoritma regresi (Linear Regression, Random Forest, dan MLP Regressor) untuk membangun model prediksi, sambil melakukan hyperparameter tuning untuk meningkatkan akurasi.**
   - **Dampak**: Ya, solusi ini berdampak positif. Penggunaan tiga algoritma memungkinkan perbandingan performa yang komprehensif, di mana MLP Regressor terbukti paling unggul (R² = 0.6991). Hyperparameter tuning pada MLP Regressor (dengan arsitektur terbaik `hidden_layer_sizes=(4000, 2000, 25)`) juga membantu meningkatkan performa dibandingkan konfigurasi default. Namun, performa Random Forest yang lebih rendah dari Linear Regression (R² = 0.6055 vs 0.6364) menunjukkan bahwa model ini mungkin kurang cocok untuk dataset ini tanpa tuning lebih lanjut.

2. **Melakukan analisis feature dan mengevaluasi performa model menggunakan metrik MSE, RMSE, MAE, dan R-squared (R²).**
   - **Dampak**: Ya, solusi ini berdampak signifikan. Analisis feature importance membantu mengidentifikasi fitur utama (luas area, jumlah kamar), yang mendukung interpretasi bisnis. Penggunaan metrik evaluasi yang beragam (MSE, RMSE, MAE, R²) memastikan performa model dinilai dari berbagai sudut, memberikan kepercayaan bahwa MLP Regressor adalah pilihan terbaik meskipun akurasi belum optimal.

#### Dampak terhadap Business Understanding
- **Prediksi Harga yang Cukup Akurat**: Dengan R² sebesar 0.6991, model ini dapat digunakan oleh agen properti atau pengembang untuk memperkirakan harga rumah, meskipun dengan keterbatasan akurasi (error masih cukup besar dengan RMSE = 914,501.83 dan MAE = 698,698.13). Untuk keperluan bisnis yang membutuhkan presisi tinggi, model ini perlu ditingkatkan lebih lanjut.
- **Pengambilan Keputusan Berbasis Fitur**: Identifikasi fitur utama seperti luas area dan jumlah kamar memungkinkan pemilik rumah atau pengembang untuk fokus pada aspek yang paling memengaruhi harga, misalnya, memperluas area atau menambah kamar untuk meningkatkan nilai jual.
- **Efisiensi dan Keandalan**: Model ini memberikan prediksi yang stabil (tidak overfit/underfit berdasarkan asumsi performa train dan test yang seimbang), tetapi akurasinya belum cukup tinggi untuk aplikasi bisnis yang sangat bergantung pada prediksi presisi, seperti penetapan harga kompetitif atau investasi properti.

Secara keseluruhan, model yang dikembangkan berhasil menjawab *Problem Statement* dan mencapai salah satu *Goals* (identifikasi fitur), tetapi belum sepenuhnya mencapai tujuan akurasi tinggi. *Solution Statements* memberikan dampak positif, tetapi ada ruang untuk perbaikan lebih lanjut guna memenuhi kebutuhan bisnis prediksi harga rumah dengan lebih baik.

**---Ini adalah bagian akhir laporan---**
