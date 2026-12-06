# Dokumentasi Penelitian
## Identifikasi Penyakit Daun Padi untuk Analisis Kinerja EfficientNet-B3 pada Kondisi Citra Terdegradasi

Repository ini mendokumentasikan penelitian klasifikasi lima kelas penyakit dan hama daun padi menggunakan EfficientNet-B3. Isi README mencakup latar belakang, dataset, tahapan eksperimen, posisi penelitian, evaluasi, dan ringkasan hasil berdasarkan paper.

---

# 1. Penelitian

## 1.1 Judul Penelitian

**Identifikasi Penyakit Daun Padi untuk Analisis Kinerja EfficientNet-B3 pada Kondisi Citra Terdegradasi**

## 1.2 Latar Belakang

Padi (*Oryza sativa L.*) merupakan komoditas pertanian yang berperan penting dalam mendukung pemenuhan kebutuhan pangan. Dalam proses budidayanya, tanaman padi dapat mengalami gangguan akibat penyakit maupun hama. Penelitian ini berfokus pada lima kategori, yaitu *Bacterial Leaf Blight*, *Blast*, *Brown Spot*, *Tungro*, dan *Hispa*. Pengenalan terhadap gangguan tersebut diperlukan sebagai salah satu dasar dalam menentukan penanganan tanaman.

Perkembangan *deep learning*, khususnya *Convolutional Neural Network* (CNN), memungkinkan proses identifikasi dilakukan dengan mempelajari karakteristik visual pada citra daun. Sejumlah penelitian telah menerapkan CNN untuk klasifikasi penyakit daun padi dan melaporkan hasil yang menjanjikan. Salah satu arsitektur yang digunakan dalam konteks tersebut adalah EfficientNet-B3, yang pada penelitian ini diterapkan melalui pendekatan *transfer learning* dengan bobot pralatih ImageNet.

Namun, performa klasifikasi yang tinggi pada citra normal belum tentu menunjukkan kemampuan model ketika kualitas citra mengalami perubahan. Gangguan *noise* dapat memengaruhi nilai piksel, sedangkan *blur* dapat mengurangi ketajaman detail visual. Perubahan tersebut berpotensi mengganggu informasi yang dipelajari model untuk membedakan karakteristik setiap kelas. Oleh karena itu, penelitian ini mengevaluasi EfficientNet-B3 pada citra bersih serta citra yang diberi Gaussian Noise dan Gaussian Blur dengan lima tingkat keparahan untuk setiap jenis gangguan.

## 1.3 Permasalahan Penelitian

Fokus permasalahan penelitian dirumuskan sebagai berikut:

> Seberapa baik EfficientNet-B3 mengklasifikasikan penyakit dan hama daun padi pada citra normal, serta bagaimana perubahan kinerjanya ketika citra mengalami Gaussian Noise dan Gaussian Blur dengan tingkat keparahan yang berbeda?

Permasalahan tersebut dikaji melalui tiga aspek:
1. Penerapan EfficientNet-B3 menggunakan *transfer learning* melalui tahap *feature extraction* dan *fine-tuning*.
2. Pengukuran kinerja model pada citra bersih sebagai acuan awal.
3. Analisis perubahan kinerja akibat Gaussian Noise dan Gaussian Blur berdasarkan tingkat keparahan gangguan.

## 1.4 Tujuan Penelitian

1. Menerapkan EfficientNet-B3 untuk mengklasifikasikan lima kelas penyakit dan hama daun padi.
2. Mengukur kinerja model pada citra tanpa gangguan.
3. Mengetahui perubahan kinerja model setelah citra pengujian diberi Gaussian Noise dan Gaussian Blur.
4. Membandingkan dampak kedua gangguan berdasarkan metrik evaluasi dan pola kesalahan prediksi.

## 1.5 Ruang Lingkup

- Objek klasifikasi terdiri atas lima kelas: *Bacterial Leaf Blight*, *Blast*, *Brown Spot*, *Tungro*, dan *Hispa*.
- Model yang digunakan adalah EfficientNet-B3 dengan bobot pralatih ImageNet.
- Pelatihan dilakukan melalui *feature extraction* dan *fine-tuning*.
- Gangguan citra yang diuji adalah Gaussian Noise dan Gaussian Blur.
- Setiap jenis gangguan diterapkan dalam lima tingkat *severity*.
- Evaluasi menggunakan *accuracy*, *precision*, *recall*, *macro F1-score*, dan *confusion matrix*.

## 1.6 Metodologi Penelitian

Tahapan eksperimen dalam paper dirangkum sebagai berikut.

1. **Pengumpulan dataset:** menggunakan dataset penyakit dan hama daun padi dari repositori Zenodo.
2. **Pemeriksaan dan penyiapan data:** memeriksa kelayakan citra, label, serta distribusi sampel.
3. **Augmentasi dan penyeimbangan data:** menerapkan transformasi geometris untuk menyamakan jumlah citra pada setiap kelas.
4. **Pembagian dataset:** memisahkan data menjadi subset pelatihan, validasi, dan pengujian.
5. **Preprocessing:** menyeragamkan kanal warna, ukuran, representasi tensor, dan normalisasi citra.
6. **Pelatihan model:** melatih EfficientNet-B3 melalui *feature extraction* dan *fine-tuning*.
7. **Evaluasi citra bersih:** mengukur kinerja menggunakan *clean test set*.
8. **Pengujian citra terdegradasi:** menerapkan Gaussian Noise dan Gaussian Blur pada lima tingkat keparahan.
9. **Analisis hasil:** membandingkan metrik klasifikasi dan pola kesalahan pada kondisi bersih maupun terdegradasi.

---

# 2. Dataset Penelitian

## 2.1 Sumber Dataset

Dataset diperoleh dari repositori publik Zenodo dengan judul *Dataset for: Semi-Supervised Deep Learning for Rice Leaf Disease and Pest Classification via IoT*. Data yang digunakan dalam penelitian ini mencakup lima kategori penyakit dan hama daun padi.

## 2.2 Distribusi Data Awal

Dataset awal terdiri atas 454 citra dengan distribusi berikut.

| No. | Kelas | Jumlah Citra |
|---:|---|---:|
| 1 | Bacterial Leaf Blight | 85 |
| 2 | Blast | 83 |
| 3 | Brown Spot | 120 |
| 4 | Tungro | 50 |
| 5 | Hispa | 116 |
| | **Total** | **454** |

Jumlah citra awal pada setiap kelas belum merata. *Brown Spot* memiliki jumlah sampel terbanyak, sedangkan *Tungro* memiliki jumlah paling sedikit.

## 2.3 Penyeimbangan Dataset

Augmentasi dan *resampling* diterapkan untuk memperoleh 500 citra pada masing-masing kelas. Setelah penyeimbangan, jumlah keseluruhan dataset menjadi 2.500 citra.

| No. | Kelas | Jumlah Citra |
|---:|---|---:|
| 1 | Bacterial Leaf Blight | 500 |
| 2 | Blast | 500 |
| 3 | Brown Spot | 500 |
| 4 | Tungro | 500 |
| 5 | Hispa | 500 |
| | **Total** | **2.500** |

## 2.4 Augmentasi Citra

Variasi citra dibentuk menggunakan transformasi geometris, meliputi:

- Translasi horizontal dan vertikal.
- Rotasi dengan sudut 45°, 60°, 90°, dan 180°.
- *Horizontal flip*.
- *Vertical flip*.
- Kombinasi rotasi dengan *horizontal flip*.
- Kombinasi rotasi dengan *vertical flip*.
- Kombinasi translasi dengan rotasi.

Transformasi tersebut digunakan untuk menambah variasi citra sekaligus mendukung proses penyeimbangan jumlah sampel antarkelas.

## 2.5 Pembagian Dataset

Dataset dibagi menggunakan rasio 70:15:15.

| Subset | Proporsi | Jumlah Citra |
|---|---:|---:|
| Training | 70% | 1.750 |
| Validation | 15% | 375 |
| Testing | 15% | 375 |
| **Total** | **100%** | **2.500** |

Pada setiap kelas terdapat 350 citra untuk *training*, 75 citra untuk *validation*, dan 75 citra untuk *testing*.

## 2.6 Preprocessing

Preprocessing dilakukan untuk menyiapkan citra dengan format masukan yang seragam bagi EfficientNet-B3.

1. **Image validation:** memeriksa kelayakan berkas dan mendeteksi citra yang rusak atau tidak dapat dibaca.
2. **Konversi RGB:** menyeragamkan citra menjadi tiga kanal warna.
3. **Resize:** mengatur sisi terpendek citra menjadi 320 piksel.
4. **Center crop:** memotong bagian tengah citra menjadi 300 × 300 piksel.
5. **Konversi tensor:** mengubah citra menjadi representasi tensor tiga kanal.
6. **Normalisasi:** menggunakan mean `[0.485, 0.456, 0.406]` dan standard deviation `[0.229, 0.224, 0.225]` berdasarkan standar ImageNet.

---

# 3. Pengembangan Model dan Pengujian

## 3.1 EfficientNet-B3

EfficientNet-B3 digunakan sebagai arsitektur klasifikasi dengan bobot pralatih ImageNet. Lapisan klasifikasi terakhir disesuaikan agar menghasilkan lima keluaran sesuai kategori pada dataset. Penyesuaian model terhadap data penelitian dilakukan melalui dua tahap *transfer learning*.

## 3.2 Tahap Pelatihan

### A. Feature Extraction

Pada tahap ini, parameter *backbone* EfficientNet-B3 dibekukan sehingga pembelajaran difokuskan pada lapisan klasifikasi yang telah disesuaikan dengan lima kelas.

Konfigurasi yang digunakan:
- Optimizer: AdamW.
- Learning rate: 0,001.
- Weight decay: 0,0001.
- Scheduler: Cosine Annealing Scheduler.
- Pelatihan: 5 epoch.

### B. Fine-Tuning

Pada tahap berikutnya, parameter *backbone* dibuka kembali agar fitur yang telah dipelajari dapat disesuaikan dengan karakteristik citra daun padi. Optimasi menerapkan *differential learning rate*.

Konfigurasi yang digunakan:
- Optimizer: AdamW.
- Learning rate *backbone*: 0,0001.
- Learning rate classifier: 0,0005.
- Weight decay: 0,0001.
- Scheduler: Cosine Annealing Scheduler.
- Maksimum pelatihan: 30 epoch.
- *Early stopping*: *patience* 7 berdasarkan *validation macro F1-score*.
- Fungsi *loss*: Cross-Entropy Loss dengan *label smoothing* 0,05.

## 3.3 Evaluasi Citra Bersih

Pengujian awal menggunakan 375 citra pada *clean test set*, yang tidak digunakan selama pelatihan maupun validasi. Metrik yang dihitung meliputi:

- **Accuracy:** proporsi prediksi benar dari seluruh sampel pengujian.
- **Precision:** ketepatan prediksi model pada suatu kelas.
- **Recall:** kemampuan model mengenali sampel yang termasuk dalam kelas sebenarnya.
- **Macro F1-score:** rata-rata F1-score seluruh kelas dengan bobot yang sama.
- **Confusion matrix:** gambaran distribusi prediksi benar dan kesalahan klasifikasi untuk setiap kelas.

Hasil pada citra bersih menjadi nilai acuan untuk menilai perubahan kinerja pada citra terdegradasi.

## 3.4 Pengujian Gaussian Noise dan Gaussian Blur

Dua jenis gangguan diterapkan pada citra uji yang sama. Masing-masing gangguan menggunakan lima tingkat *severity*.

| Severity | Gaussian Noise | Gaussian Blur |
|---:|---:|---:|
| 1 | 0,08 | 1 |
| 2 | 0,12 | 2 |
| 3 | 0,18 | 3 |
| 4 | 0,26 | 4 |
| 5 | 0,38 | 6 |

Parameter gangguan diadaptasi dari konfigurasi ImageNet-C, dengan penyesuaian parameter Gaussian Blur mengikuti implementasi penelitian.

Gaussian Noise digunakan untuk merepresentasikan penambahan derau acak pada nilai piksel. Adapun Gaussian Blur digunakan untuk menggambarkan penurunan ketajaman citra. Pengujian ini memungkinkan pengamatan terhadap respons model pada dua karakteristik degradasi yang berbeda.

## 3.5 Pengukuran Penurunan Kinerja

Hasil pada setiap kondisi gangguan dibandingkan dengan nilai *clean test set*. Penurunan akurasi dihitung menggunakan selisih dan persentase penurunan relatif.

\[
\Delta A = A_{\text{clean}} - A_{\text{corrupted}}
\]

\[
D_A =
\frac{A_{\text{clean}}-A_{\text{corrupted}}}
{A_{\text{clean}}}\times100\%
\]

Keterangan:
- \(A_{\text{clean}}\): akurasi pada citra tanpa gangguan.
- \(A_{\text{corrupted}}\): akurasi pada citra yang telah diberi gangguan.
- \(\Delta A\): selisih akurasi.
- \(D_A\): penurunan akurasi relatif.

Selain metrik kuantitatif, *confusion matrix* dianalisis untuk mengamati perubahan kecenderungan prediksi pada setiap kelas.

---

# 4. Research Gap dan Posisi Penelitian

## 4.1 Penelitian Terdahulu

Penelitian sebelumnya telah menerapkan EfficientNet-B3 untuk klasifikasi penyakit daun padi. Salah satu studi menggunakan arsitektur tersebut untuk mengenali *Brown Spot* dan *Bacterial Leaf Blight* dengan akurasi 79,53%. Studi lain menggunakannya untuk kategori *Brown Spot*, *Healthy*, *Hispa*, dan *Leaf Blast*, dengan akurasi pengujian 89,18%.

Selain itu, penelitian Singh et al. menerapkan ResNet-34 yang dikombinasikan dengan *Convolutional Block Attention Module* (CBAM) pada dataset PaddyDoctor. Evaluasi penelitian tersebut mencakup citra bersih dan citra yang mengalami Gaussian Noise serta Gaussian Blur.

Dengan demikian, klasifikasi penyakit daun padi menggunakan deep learning maupun pengujian terhadap gangguan citra telah dibahas pada penelitian terdahulu. Penelitian ini memusatkan kajian pada pengukuran perubahan kinerja EfficientNet-B3 untuk lima kelas yang digunakan, dengan dua jenis gangguan yang diuji secara terkontrol.

## 4.2 Research Gap yang Dikaji

Fokus celah kajian dalam penelitian ini adalah perlunya mengetahui apakah kinerja EfficientNet-B3 yang tinggi pada citra normal dapat dipertahankan ketika citra mengalami gangguan dengan karakteristik dan tingkat keparahan berbeda.

Pertanyaan penelitian yang menjadi dasar pengujian adalah:

> Bagaimana perubahan kinerja EfficientNet-B3 dalam mengklasifikasikan penyakit dan hama daun padi ketika citra uji mengalami Gaussian Noise dan Gaussian Blur pada lima tingkat keparahan?

## 4.3 Posisi Penelitian

| Aspek | Studi Terdahulu yang Dirujuk | Penelitian Ini |
|---|---|---|
| Arsitektur | EfficientNet-B3 dan ResNet-34 + CBAM | EfficientNet-B3 |
| Objek | Klasifikasi penyakit daun padi | Lima kelas penyakit dan hama daun padi |
| Kondisi uji | Citra bersih dan gangguan pada studi terkait | Citra bersih, Gaussian Noise, dan Gaussian Blur |
| Tingkat gangguan | Mengikuti rancangan masing-masing studi | Lima tingkat severity untuk setiap gangguan |
| Fokus | Kinerja klasifikasi dan pengujian gangguan pada studi terkait | Perbandingan perubahan kinerja EfficientNet-B3 pada dua jenis degradasi |

---

# 5. Research Mind Map dan Alur Eksperimen

## 5.1 Mind Map

**Topik utama: Identifikasi Penyakit Daun Padi untuk Analisis Kinerja EfficientNet-B3 pada Kondisi Citra Terdegradasi**

- **A. Permasalahan**
  - Penyakit dan hama pada tanaman padi.
  - Identifikasi berdasarkan citra daun.
  - Penurunan kualitas citra akibat gangguan visual.
  - Perbedaan kinerja model pada citra bersih dan terdegradasi.

- **B. Dataset**
  - Sumber data: Zenodo.
  - Jumlah awal: 454 citra.
  - Lima kelas penyakit dan hama.
  - Augmentasi dan penyeimbangan menjadi 2.500 citra.
  - Pembagian training, validation, dan testing.

- **C. Preprocessing**
  - Image validation.
  - Konversi RGB.
  - Resize sisi terpendek menjadi 320 piksel.
  - Center crop 300 × 300 piksel.
  - Konversi tensor.
  - Normalisasi ImageNet.

- **D. Pemodelan**
  - EfficientNet-B3.
  - Bobot pralatih ImageNet.
  - Feature extraction.
  - Fine-tuning.
  - AdamW dan Cosine Annealing Scheduler.

- **E. Pengujian**
  - Clean test set.
  - Gaussian Noise severity 1–5.
  - Gaussian Blur severity 1–5.

- **F. Evaluasi**
  - Accuracy, Precision, Recall, dan Macro F1-score.
  - Confusion matrix.
  - Pengukuran penurunan akurasi.
  - Perbandingan dampak kedua gangguan.

## 5.2 Alur Eksperimen

```text
Dataset Penyakit dan Hama Daun Padi
                 |
                 v
       Pemeriksaan Dataset
                 |
                 v
       Augmentasi dan Resampling
                 |
                 v
        Pembagian Dataset
                 |
                 v
          Preprocessing
                 |
                 v
       Pelatihan EfficientNet-B3
                 |
        +--------+--------+
        |                 |
        v                 v
 Feature Extraction   Fine-Tuning
        |                 |
        +--------+--------+
                 |
                 v
       Evaluasi Clean Test Set
                 |
                 v
       Pengujian Citra Terdegradasi
                 |
          +------+------+
          |             |
          v             v
    Gaussian Noise  Gaussian Blur
      Severity 1-5   Severity 1-5
          |             |
          +------+------+
                 |
                 v
         Evaluasi Metrik
                 |
                 v
       Analisis Penurunan Kinerja
                 |
                 v
       Perbandingan Hasil Pengujian
                 |
                 v
             Kesimpulan
```

---

# 6. Evaluation Metric dan Hasil Penelitian

## 6.1 Metrik Evaluasi

### A. Accuracy

Menggambarkan proporsi prediksi yang tepat terhadap seluruh sampel pengujian.

\[
Accuracy = \frac{\text{Jumlah Prediksi Benar}}
{\text{Jumlah Seluruh Sampel}}
\]

### B. Precision

Menunjukkan ketepatan prediksi model untuk suatu kelas.

\[
Precision = \frac{TP}{TP+FP}
\]

### C. Recall

Mengukur kemampuan model dalam mengenali sampel yang benar-benar berasal dari suatu kelas.

\[
Recall = \frac{TP}{TP+FN}
\]

### D. F1-Score

Merupakan rata-rata harmonik Precision dan Recall.

\[
F1 = 2 \times
\frac{Precision \times Recall}
{Precision + Recall}
\]

*Macro F1-score* dihitung dengan merata-ratakan F1-score dari seluruh kelas tanpa pembobotan berdasarkan jumlah sampel masing-masing kelas.

### E. Confusion Matrix

Digunakan untuk mengamati jumlah prediksi benar dan kesalahan klasifikasi pada setiap kelas, termasuk perubahan pola prediksi ketika citra mengalami gangguan.

## 6.2 Hasil Pengujian Citra Bersih

Evaluasi terhadap 375 citra bersih menghasilkan nilai berikut.

| Metrik | Hasil |
|---|---:|
| Accuracy | 99,73% |
| Precision | 99,74% |
| Recall | 99,73% |
| Macro F1-score | 99,73% |

Hasil ini menunjukkan bahwa EfficientNet-B3 dapat mengklasifikasikan kelima kelas dengan tingkat ketepatan yang sangat tinggi pada kondisi citra tanpa gangguan.

## 6.3 Hasil Pengujian Gaussian Noise

| Severity | Accuracy | Precision | Recall | Macro F1-score |
|---:|---:|---:|---:|---:|
| 1 | 23,47% | 40,29% | 23,47% | 14,27% |
| 2 | 20,27% | 24,07% | 20,27% | 7,28% |
| 3 | 20,00% | 4,02% | 20,00% | 6,70% |
| 4 | 20,00% | 4,00% | 20,00% | 6,67% |
| 5 | 20,00% | 4,00% | 20,00% | 6,67% |

Gaussian Noise menyebabkan penurunan kinerja yang tajam sejak severity pertama. Pada severity 4 dan 5, seluruh citra uji diprediksi sebagai kelas *Hispa*. Temuan tersebut menunjukkan bahwa model kesulitan mempertahankan kemampuan membedakan kelas ketika derau semakin kuat.

## 6.4 Hasil Pengujian Gaussian Blur

| Severity | Accuracy | Precision | Recall | Macro F1-score |
|---:|---:|---:|---:|---:|
| 1 | 98,67% | 98,68% | 98,67% | 98,67% |
| 2 | 87,73% | 89,27% | 87,73% | 86,99% |
| 3 | 80,00% | 83,07% | 80,00% | 78,02% |
| 4 | 70,13% | 75,15% | 70,13% | 67,71% |
| 5 | 53,60% | 65,16% | 53,60% | 49,05% |

Gaussian Blur menghasilkan penurunan kinerja secara bertahap. Model masih memperoleh akurasi tinggi pada severity pertama, tetapi kemampuan klasifikasinya berkurang seiring meningkatnya pengaburan citra.

## 6.5 Perbandingan Penurunan Accuracy

| Jenis Gangguan | Severity | Penurunan (Poin Persentase) | Penurunan Relatif |
|---|---:|---:|---:|
| Gaussian Noise | 1 | 76,26 | 76,47% |
| Gaussian Noise | 2 | 79,46 | 79,68% |
| Gaussian Noise | 3 | 79,43 | 79,95% |
| Gaussian Noise | 4 | 79,43 | 79,95% |
| Gaussian Noise | 5 | 79,43 | 79,95% |
| Gaussian Blur | 1 | 1,06 | 1,07% |
| Gaussian Blur | 2 | 12,00 | 12,04% |
| Gaussian Blur | 3 | 19,73 | 19,79% |
| Gaussian Blur | 4 | 29,60 | 29,68% |
| Gaussian Blur | 5 | 46,13 | 46,26% |

## 6.6 Interpretasi Hasil

1. **Gaussian Noise:** menjadi gangguan dengan dampak paling besar. Akurasi turun menjadi 23,47% pada severity pertama dan mencapai 20,00% pada severity ketiga hingga kelima. Pada dua tingkat tertinggi, seluruh citra diprediksi sebagai *Hispa*.
2. **Gaussian Blur:** menyebabkan penurunan yang lebih berangsur. Akurasi berkurang dari 98,67% pada severity pertama menjadi 53,60% pada severity kelima.
3. **Perbandingan gangguan:** pada konfigurasi pengujian penelitian ini, Gaussian Noise lebih memengaruhi kinerja EfficientNet-B3 dibandingkan Gaussian Blur.

Temuan tersebut memperlihatkan bahwa hasil klasifikasi pada citra bersih belum cukup untuk menggambarkan kemampuan model pada seluruh kondisi visual. Karakteristik dan tingkat keparahan gangguan perlu diperhatikan dalam evaluasi model klasifikasi citra.

---

# 7. Kesimpulan Penelitian

EfficientNet-B3 yang dilatih melalui *feature extraction* dan *fine-tuning* memperoleh akurasi sebesar 99,73% pada citra bersih. Meskipun demikian, kinerja model berkurang ketika citra pengujian diberi gangguan.

Gaussian Noise menghasilkan dampak paling besar, dengan akurasi sebesar 20,00% pada severity 3 hingga 5. Sementara itu, Gaussian Blur menurunkan akurasi secara bertahap hingga 53,60% pada tingkat keparahan tertinggi.

Hasil ini menegaskan bahwa evaluasi model tidak cukup hanya dilakukan pada citra normal. Pengujian dengan gangguan visual dapat memberikan gambaran tambahan mengenai keterbatasan model ketika menghadapi perubahan kualitas citra.

---

# Referensi dan Sumber Data

1. **Dataset Zenodo:** *Dataset for: Semi-Supervised Deep Learning for Rice Leaf Disease and Pest Classification via IoT*.
2. **EfficientNet:** Tan, M. dan Le, Q. V., *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*.
3. **ImageNet-C:** Hendrycks, D. dan Dietterich, T., *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*.
4. **Penelitian pembanding:** Singh et al., penelitian klasifikasi penyakit daun padi menggunakan ResNet-34 dan CBAM pada dataset PaddyDoctor.

Nomor sitasi dalam paper mengacu pada daftar pustaka naskah penelitian. Untuk penelusuran sumber secara lengkap, gunakan daftar pustaka yang tercantum pada paper.

## Kata Kunci

EfficientNet-B3, klasifikasi penyakit daun padi, hama tanaman padi, transfer learning, feature extraction, fine-tuning, Gaussian Noise, Gaussian Blur, citra terdegradasi, robustness, image classification.
