# Identifikasi Penyakit Daun Padi untuk Analisis Kinerja EfficientNet-B3 pada Kondisi Citra Terdegradasi

---

## 1. Riset Kecil dan Formulasi Masalah

### A. Latar Belakang dan Riset Kecil

Padi (*Oryza sativa L.*) merupakan komoditas pertanian yang berperan penting dalam menunjang pemenuhan kebutuhan pangan di Indonesia [1]. Dalam kegiatan budidayanya, produksi padi dapat menghadapi gangguan akibat serangan organisme pengganggu tanaman yang berpotensi menimbulkan kerugian apabila tidak ditangani secara tepat [2]. Gangguan pada tanaman padi yang menjadi perhatian antara lain *bacterial leaf blight*, *blast*, dan *tungro* [3], serta *brown spot* [4]. Selain penyakit tersebut, tanaman padi juga dapat terserang hama, salah satunya *hispa* (*Dicladispa armigera*) [5].

Penentuan jenis penyakit atau hama secara tepat diperlukan agar tindakan pengendalian dapat disesuaikan dengan gangguan yang ditemukan pada tanaman [6]. Akan tetapi, pemeriksaan secara manual membutuhkan pengetahuan khusus karena beberapa penyakit menunjukkan gejala visual yang hampir serupa, sehingga berpotensi menimbulkan kekeliruan dalam proses identifikasi [7]. Perkembangan *deep learning*, khususnya *Convolutional Neural Network* (CNN), memberikan pendekatan alternatif untuk mengenali gangguan tanaman melalui fitur visual pada citra daun yang dipelajari secara otomatis [8].

Sejumlah penelitian telah menerapkan CNN untuk klasifikasi penyakit daun padi dan melaporkan hasil akurasi yang tinggi. Sebagai contoh, penelitian terdahulu memperoleh akurasi sebesar 94,33% menggunakan DenseNet121 dan 98,8% menggunakan AlexNet dengan pendekatan *transfer learning* [9]. Walaupun demikian, pemilihan model tidak hanya mempertimbangkan hasil akurasi, tetapi juga perlu memperhatikan kompleksitas komputasi serta kemampuan model dalam menghadapi perubahan kondisi citra [10]. Pertimbangan efisiensi dan kemampuan ekstraksi fitur tersebut menjadi salah satu dasar pemilihan arsitektur yang sesuai untuk klasifikasi [11].

Salah satu arsitektur yang digunakan dalam penelitian ini adalah **EfficientNet-B3**. Arsitektur EfficientNet menerapkan metode *compound scaling* untuk menyeimbangkan dimensi kedalaman jaringan, lebar jaringan, dan resolusi masukan [12]. EfficientNet-B3 dipilih sebagai model klasifikasi dengan memanfaatkan bobot pralatih ImageNet melalui pendekatan *transfer learning*. Penerapan arsitektur ini pada klasifikasi penyakit daun padi telah dilaporkan dalam penelitian sebelumnya. Anggiratih et al. menggunakan EfficientNet-B3 untuk mengklasifikasikan *brown spot* dan *bacterial leaf blight* serta memperoleh akurasi 79,53% [13]. Penelitian lain menerapkan EfficientNet-B3 pada kategori *brown spot*, *healthy*, *hispa*, dan *leaf blast*, dengan akurasi pengujian sebesar 89,18% melalui *discriminative fine-tuning* [14].

Hasil klasifikasi yang baik pada citra pengujian normal belum dapat langsung menggambarkan kemampuan model ketika kualitas citra mengalami penurunan [15]. Dalam penerapannya, citra daun padi dapat mengalami gangguan visual, seperti *noise* dan *blur*, yang dapat mengubah informasi piksel atau mengurangi ketajaman detail pada citra. Perubahan tersebut berpotensi menyulitkan model dalam mengenali karakteristik warna, tekstur, dan pola bercak yang menjadi pembeda antarkelas. Oleh sebab itu, kinerja model perlu dianalisis tidak hanya pada citra tanpa gangguan, tetapi juga pada citra yang mengalami degradasi.

Berdasarkan permasalahan tersebut, penelitian ini mengevaluasi kinerja **EfficientNet-B3** dalam mengklasifikasikan lima kelas penyakit dan hama daun padi pada kondisi citra normal maupun terdegradasi. Gangguan yang digunakan adalah **Gaussian Noise**, untuk merepresentasikan derau acak pada nilai piksel, dan **Gaussian Blur**, untuk merepresentasikan penurunan ketajaman citra. Masing-masing gangguan diterapkan dalam lima tingkat keparahan. Kinerja model dianalisis menggunakan *accuracy*, *precision*, *recall*, dan *macro F1-score*, serta *confusion matrix*, sehingga perubahan hasil klasifikasi pada setiap kondisi gangguan dapat diamati.

### B. Formulasi Masalah (Rumusan Masalah)

1. **Implementasi Model:** Bagaimana penerapan EfficientNet-B3 dengan pendekatan *transfer learning* melalui tahapan *feature extraction* dan *fine-tuning* untuk mengklasifikasikan penyakit dan hama daun padi?
2. **Evaluasi Citra Terdegradasi:** Bagaimana kinerja EfficientNet-B3 ketika citra daun padi diberikan gangguan Gaussian Noise dan Gaussian Blur pada lima tingkat keparahan?
3. **Analisis Kinerja:** Bagaimana perbedaan pengaruh Gaussian Noise dan Gaussian Blur terhadap kinerja EfficientNet-B3 berdasarkan *accuracy*, *precision*, *recall*, dan *macro F1-score*, serta pola kesalahan klasifikasi pada setiap kelas?

---

## Rencana Topik yang Dipilih

### A. Judul Penelitian

**IDENTIFIKASI PENYAKIT DAUN PADI UNTUK ANALISIS KINERJA EFFICIENTNET-B3 PADA KONDISI CITRA TERDEGRADASI**

### B. Alur dan Tahapan Penelitian

1. **Pengumpulan Data Sekunder**
   - Menggunakan dataset publik dari repositori Zenodo berjudul *Dataset for: Semi-Supervised Deep Learning for Rice Leaf Disease and Pest Classification via IoT* [16].
   - Dataset awal terdiri atas 454 citra dalam lima kelas:
     - *Bacterial Leaf Blight*: 85 citra.
     - *Blast*: 83 citra.
     - *Brown Spot*: 120 citra.
     - *Tungro*: 50 citra.
     - *Hispa*: 116 citra.

2. **Augmentasi dan Resampling**
   - Menyeimbangkan jumlah data menjadi 500 citra pada setiap kelas sehingga diperoleh 2.500 citra.
   - Menerapkan transformasi geometris berupa translasi, rotasi, *horizontal flip*, dan *vertical flip* [18].
   - Menggunakan rotasi dengan sudut 45°, 60°, 90°, dan 180°.
   - Mengombinasikan beberapa transformasi, yaitu rotasi dengan *horizontal flip*, rotasi dengan *vertical flip*, serta translasi dengan rotasi.

3. **Pembagian Dataset**
   - Membagi dataset menjadi data pelatihan (*training*), validasi (*validation*), dan pengujian (*testing*).
   - Menggunakan rasio pembagian 70:15:15.
   - Menghasilkan 1.750 citra untuk pelatihan, 375 citra untuk validasi, dan 375 citra untuk pengujian.
   - Setiap kelas memiliki 350 citra pelatihan, 75 citra validasi, dan 75 citra pengujian.

4. **Preprocessing Data**
   - Melakukan *image validation* untuk memeriksa kelayakan citra dan mendeteksi berkas yang rusak atau tidak dapat dibaca.
   - Mengonversi citra ke format RGB [19].
   - Mengubah sisi terpendek citra menjadi 320 piksel, kemudian menerapkan *center crop* menjadi 300 × 300 piksel.
   - Mengonversi citra menjadi tensor dengan tiga kanal warna.
   - Melakukan normalisasi menggunakan mean `[0.485, 0.456, 0.406]` dan standard deviation `[0.229, 0.224, 0.225]` berdasarkan konfigurasi ImageNet [20].

5. **Pengembangan dan Pelatihan Model EfficientNet-B3**
   - Menggunakan EfficientNet-B3 dengan bobot pralatih ImageNet [20].
   - Mengganti lapisan klasifikasi terakhir menjadi lima keluaran sesuai jumlah kelas.
   - Menerapkan *transfer learning* melalui dua tahap [21]:
     - **Feature Extraction:** Membekukan parameter pada bagian *backbone* dan melatih lapisan klasifikasi selama 5 epoch.
     - **Fine-Tuning:** Membuka kembali parameter *backbone* agar dapat disesuaikan dengan karakteristik citra daun padi, dengan jumlah maksimum 30 epoch.
   - Menggunakan optimizer AdamW dengan *weight decay* 0,0001 [23].
   - Menerapkan *learning rate* 0,001 pada tahap *feature extraction*. Pada tahap *fine-tuning*, menggunakan *differential learning rate*, yaitu 0,0001 untuk *backbone* dan 0,0005 untuk lapisan klasifikasi.
   - Menggunakan *Cosine Annealing Scheduler* pada kedua tahap pelatihan [24].
   - Menggunakan *Cross-Entropy Loss* dengan *label smoothing* sebesar 0,05 [26].
   - Menerapkan *early stopping* dengan *patience* 7 berdasarkan nilai *validation macro F1-score*.

6. **Evaluasi Model pada Citra Bersih**
   - Menguji model menggunakan 375 citra pada *clean test set* yang tidak digunakan dalam pelatihan maupun validasi.
   - Mengukur kinerja menggunakan *accuracy*, *precision*, *recall*, dan *macro F1-score*.
   - Menggunakan *confusion matrix* untuk mengamati prediksi benar dan kesalahan klasifikasi pada setiap kelas.
   - Menjadikan hasil pengujian citra bersih sebagai acuan kinerja model sebelum diberikan gangguan.

7. **Pengujian Citra Terdegradasi**
   - Menggunakan *test set* dan bobot model yang sama pada seluruh skenario pengujian.
   - Menerapkan dua jenis gangguan dengan lima tingkat keparahan:
     - **Gaussian Noise:** Parameter 0,08; 0,12; 0,18; 0,26; dan 0,38.
     - **Gaussian Blur:** Parameter 1; 2; 3; 4; dan 6.
   - Mengadaptasi parameter gangguan dari konfigurasi ImageNet-C [28], dengan penyesuaian parameter Gaussian Blur sesuai implementasi penelitian.

8. **Analisis Hasil Pengujian**
   - Membandingkan hasil pengujian pada citra bersih dan citra terdegradasi untuk setiap tingkat keparahan.
   - Menganalisis perubahan *accuracy*, *precision*, *recall*, dan *macro F1-score*.
   - Menghitung penurunan akurasi berdasarkan selisih dan persentase penurunan relatif terhadap akurasi citra bersih.
   - Membandingkan *confusion matrix* dan distribusi hasil prediksi untuk mengidentifikasi pola kesalahan klasifikasi.
   - Menentukan jenis gangguan dan tingkat keparahan yang paling memengaruhi kinerja EfficientNet-B3.

### C. Ringkasan Hasil Penelitian

- **Citra bersih:** EfficientNet-B3 memperoleh *accuracy* 99,73%, *precision* 99,74%, *recall* 99,73%, dan *macro F1-score* 99,73%.
- **Gaussian Noise:** *Accuracy* turun menjadi 23,47% pada *severity* 1 dan mencapai 20,00% pada *severity* 3 hingga 5. Pada *severity* 4 dan 5, seluruh citra uji diprediksi sebagai kelas *Hispa*.
- **Gaussian Blur:** *Accuracy* menurun secara bertahap dari 98,67% pada *severity* 1 menjadi 53,60% pada *severity* 5. Pada tingkat keparahan tertinggi, *macro F1-score* mencapai 49,05%.
- **Temuan utama:** Gaussian Noise memberikan dampak lebih besar terhadap kinerja EfficientNet-B3 dibandingkan Gaussian Blur pada konfigurasi pengujian penelitian. Hasil ini memperlihatkan bahwa kinerja tinggi pada citra bersih belum tentu dapat dipertahankan ketika citra mengalami gangguan.

---

## Catatan Penyusunan

- Bagian latar belakang disusun mengikuti urutan pembahasan pada bagian Pendahuluan paper, tetapi kalimatnya dirumuskan ulang agar tidak menyalin redaksi paper maupun contoh README.
- Nomor sitasi pada latar belakang mengikuti nomor referensi yang digunakan dalam paper. Nomor tersebut merujuk pada daftar pustaka paper, bukan daftar pustaka baru.
- Rincian metode dan hasil disesuaikan dengan bagian Metode Penelitian serta Hasil dan Pembahasan pada paper.
