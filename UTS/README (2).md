# Identifikasi Penyakit Daun Padi untuk Analisis Kinerja EfficientNet-B3 pada Kondisi Citra Terdegradasi

------------------------------------------------------------------------

## 1. Riset Kecil dan Formulasi Masalah

### A. Latar Belakang dan Riset Kecil

Padi (*Oryza sativa L.*) merupakan salah satu komoditas pertanian yang
memiliki peranan strategis dalam mendukung pemenuhan kebutuhan pangan.
Namun, produktivitas tanaman padi dapat terganggu oleh serangan
organisme pengganggu tanaman, baik berupa penyakit maupun hama. Beberapa
gangguan yang menjadi perhatian dalam penelitian ini meliputi *bacterial
leaf blight*, *blast*, *brown spot*, *tungro*, dan *hispa*. Identifikasi
yang tepat diperlukan agar tindakan pengendalian dapat disesuaikan
dengan jenis gangguan yang menyerang tanaman.

Perkembangan teknologi *computer vision* dan *deep learning*
memungkinkan identifikasi penyakit dan hama tanaman dilakukan secara
otomatis melalui analisis citra daun. Salah satu pendekatan yang banyak
digunakan adalah *Convolutional Neural Network* (CNN), yang mampu
mempelajari dan mengekstraksi fitur visual citra secara otomatis.
Penelitian ini menggunakan arsitektur **EfficientNet-B3** dengan
pendekatan *transfer learning* menggunakan bobot pralatih ImageNet.
EfficientNet menerapkan pendekatan *compound scaling* untuk
menyeimbangkan kedalaman jaringan, lebar jaringan, dan resolusi input.

Meskipun model klasifikasi dapat menghasilkan akurasi tinggi pada citra
normal, kinerja tersebut belum tentu dapat dipertahankan ketika kualitas
citra mengalami penurunan. Dalam kondisi pengambilan gambar yang tidak
ideal, citra daun dapat mengalami gangguan visual seperti *noise* dan
*blur*. Gangguan tersebut berpotensi mengubah nilai piksel atau
mengurangi ketajaman citra sehingga karakteristik warna, tekstur, dan
pola bercak yang digunakan model untuk membedakan kelas menjadi kurang
jelas.

Penelitian ini menggunakan dataset penyakit dan hama daun padi yang
bersumber dari repositori publik Zenodo dengan judul *Dataset for:
Semi-Supervised Deep Learning for Rice Leaf Disease and Pest
Classification via IoT*. Dataset awal terdiri atas 454 citra yang
terbagi menjadi lima kelas dengan distribusi tidak seimbang. Untuk
menyamakan jumlah sampel setiap kelas, dilakukan augmentasi dan
*resampling* sehingga diperoleh 2.500 citra, masing-masing 500 citra
untuk setiap kelas.

Penelitian ini berfokus pada evaluasi kinerja EfficientNet-B3 dalam dua
kondisi, yaitu citra bersih (*clean images*) dan citra terdegradasi
(*degraded images*). Dua jenis gangguan yang diuji adalah:

1.  **Gaussian Noise:** Gangguan berupa penambahan derau acak pada nilai
    piksel citra. Pengujian dilakukan menggunakan lima tingkat keparahan
    (*severity*) dengan parameter 0,08; 0,12; 0,18; 0,26; dan 0,38.
2.  **Gaussian Blur:** Gangguan berupa pengurangan ketajaman citra.
    Pengujian dilakukan menggunakan lima tingkat keparahan dengan
    parameter 1; 2; 3; 4; dan 6.

Pelatihan model dilakukan melalui dua tahap *transfer learning*, yaitu
*feature extraction* dan *fine-tuning*. Kinerja model kemudian
dievaluasi menggunakan metrik *accuracy*, *precision*, *recall*, dan
*macro F1-score*, serta analisis *confusion matrix*. Dengan demikian,
penelitian ini tidak hanya mengukur kemampuan klasifikasi pada citra
normal, tetapi juga menganalisis perubahan kinerja model ketika
menghadapi jenis dan tingkat gangguan citra yang berbeda.

### B. Formulasi Masalah (Rumusan Masalah)

1.  **Implementasi Model:** Bagaimana implementasi EfficientNet-B3
    menggunakan pendekatan *transfer learning* melalui tahapan *feature
    extraction* dan *fine-tuning* untuk mengklasifikasikan lima kelas
    penyakit dan hama daun padi?
2.  **Evaluasi pada Citra Terdegradasi:** Bagaimana kinerja
    EfficientNet-B3 ketika citra masukan diberikan gangguan Gaussian
    Noise dan Gaussian Blur pada lima tingkat keparahan?
3.  **Analisis Ketahanan Kinerja:** Bagaimana perbedaan penurunan
    kinerja EfficientNet-B3 antara Gaussian Noise dan Gaussian Blur
    berdasarkan metrik *accuracy*, *precision*, *recall*, dan *macro
    F1-score*, serta bagaimana perubahan pola kesalahan klasifikasi pada
    setiap kelas?

------------------------------------------------------------------------

## Rencana Topik yang Dipilih

### A. Judul Penelitian

**IDENTIFIKASI PENYAKIT DAUN PADI UNTUK ANALISIS KINERJA EFFICIENTNET-B3
PADA KONDISI CITRA TERDEGRADASI**

### B. Alur dan Tahapan Penelitian

1.  **Pengumpulan Data Sekunder**
    -   Menggunakan dataset publik dari repositori Zenodo berjudul
        *Dataset for: Semi-Supervised Deep Learning for Rice Leaf
        Disease and Pest Classification via IoT*.
    -   Dataset awal terdiri atas 454 citra dalam lima kelas:
        -   *Bacterial Leaf Blight*: 85 citra.
        -   *Blast*: 83 citra.
        -   *Brown Spot*: 120 citra.
        -   *Tungro*: 50 citra.
        -   *Hispa*: 116 citra.
2.  **Augmentasi dan Resampling**
    -   Menyeimbangkan jumlah citra menjadi 500 citra pada setiap kelas
        sehingga total dataset menjadi 2.500 citra.
    -   Menerapkan empat transformasi geometris, yaitu translasi,
        rotasi, *horizontal flip*, dan *vertical flip*.
    -   Menggunakan rotasi dengan sudut 45°, 60°, 90°, dan 180°.
    -   Mengombinasikan beberapa transformasi, seperti rotasi dengan
        *horizontal flip*, rotasi dengan *vertical flip*, serta
        translasi dengan rotasi.
3.  **Pembagian Dataset**
    -   Membagi dataset menjadi data pelatihan (*training*), validasi
        (*validation*), dan pengujian (*testing*).
    -   Menggunakan rasio 70:15:15.
    -   Menghasilkan 1.750 citra data pelatihan, 375 citra data
        validasi, dan 375 citra data pengujian.
    -   Setiap subset memiliki distribusi proporsional, yaitu 350 citra
        pelatihan, 75 citra validasi, dan 75 citra pengujian untuk
        setiap kelas.
4.  **Preprocessing Data**
    -   Melakukan *image validation* untuk memeriksa kelayakan citra dan
        mendeteksi berkas yang rusak atau tidak dapat dibaca.
    -   Mengonversi citra ke format RGB.
    -   Mengubah sisi terpendek citra menjadi 320 piksel, kemudian
        menerapkan *center crop* menjadi 300 × 300 piksel.
    -   Mengonversi citra ke tensor dengan tiga kanal warna.
    -   Melakukan normalisasi menggunakan mean `[0.485, 0.456, 0.406]`
        dan standard deviation `[0.229, 0.224, 0.225]` berdasarkan
        standar ImageNet.
5.  **Pengembangan dan Pelatihan Model EfficientNet-B3**
    -   Menggunakan EfficientNet-B3 dengan bobot pralatih ImageNet.
    -   Mengganti lapisan klasifikasi terakhir menjadi lima keluaran
        sesuai jumlah kelas.
    -   Menerapkan *transfer learning* melalui dua tahap:
        -   **Feature Extraction:** Membekukan parameter pada bagian
            *backbone* dan melatih lapisan klasifikasi selama 5 epoch.
        -   **Fine-Tuning:** Membuka kembali parameter *backbone* untuk
            disesuaikan dengan karakteristik citra daun padi, dengan
            maksimum 30 epoch.
    -   Menggunakan optimizer AdamW dan *Cosine Annealing Scheduler*.
    -   Menggunakan *learning rate* 0,001 pada tahap *feature
        extraction*. Pada tahap *fine-tuning*, menggunakan *differential
        learning rate*, yaitu 0,0001 untuk *backbone* dan 0,0005 untuk
        lapisan klasifikasi.
    -   Menggunakan *weight decay* 0,0001 dan *Cross-Entropy Loss*
        dengan *label smoothing* 0,05.
    -   Menerapkan *early stopping* dengan *patience* 7 berdasarkan
        *validation macro F1-score*.
6.  **Evaluasi Model pada Citra Bersih**
    -   Menguji model menggunakan 375 citra pada *clean test set* yang
        tidak digunakan dalam pelatihan maupun validasi.
    -   Mengukur kinerja menggunakan *accuracy*, *precision*, *recall*,
        dan *macro F1-score*.
    -   Menggunakan *confusion matrix* untuk melihat distribusi prediksi
        benar dan kesalahan klasifikasi pada setiap kelas.
    -   Menetapkan hasil evaluasi citra bersih sebagai kinerja dasar
        (*baseline*) untuk perbandingan dengan hasil pengujian citra
        terdegradasi.
7.  **Pengujian Citra Terdegradasi**
    -   Menggunakan *test set* dan bobot model yang sama untuk seluruh
        skenario pengujian.
    -   Menerapkan dua jenis gangguan:
        -   **Gaussian Noise:** Lima tingkat keparahan dengan parameter
            0,08; 0,12; 0,18; 0,26; dan 0,38.
        -   **Gaussian Blur:** Lima tingkat keparahan dengan parameter
            1; 2; 3; 4; dan 6.
    -   Mengadaptasi parameter gangguan dari konfigurasi ImageNet-C,
        dengan penyesuaian nilai Gaussian Blur sesuai implementasi
        penelitian.
8.  **Analisis Hasil Pengujian**
    -   Membandingkan hasil pengujian citra bersih dan citra
        terdegradasi pada setiap tingkat keparahan.
    -   Menganalisis perubahan *accuracy*, *precision*, *recall*, dan
        *macro F1-score*.
    -   Menghitung penurunan akurasi berdasarkan selisih dan persentase
        penurunan relatif terhadap akurasi citra bersih.
    -   Membandingkan *confusion matrix* dan distribusi hasil prediksi
        untuk mengidentifikasi kecenderungan kesalahan klasifikasi.
    -   Menentukan jenis gangguan dan tingkat keparahan yang paling
        memengaruhi kinerja EfficientNet-B3.

### C. Ringkasan Hasil Penelitian

-   **Kinerja pada citra bersih:** EfficientNet-B3 memperoleh *accuracy*
    99,73%, *precision* 99,74%, *recall* 99,73%, dan *macro F1-score*
    99,73%.
-   **Pengujian Gaussian Noise:** *Accuracy* turun menjadi 23,47% pada
    *severity* 1 dan mencapai 20,00% pada *severity* 3 hingga 5. Pada
    *severity* 4 dan 5, seluruh citra uji diprediksi sebagai kelas
    *Hispa*.
-   **Pengujian Gaussian Blur:** *Accuracy* menurun secara bertahap dari
    98,67% pada *severity* 1 menjadi 53,60% pada *severity* 5. Pada
    tingkat keparahan tertinggi, *macro F1-score* mencapai 49,05%.
-   **Temuan utama:** Gaussian Noise memberikan dampak lebih besar
    terhadap kinerja EfficientNet-B3 dibandingkan Gaussian Blur pada
    konfigurasi pengujian yang digunakan. Hasil ini memperlihatkan bahwa
    akurasi tinggi pada citra bersih belum tentu menjamin kinerja yang
    sama ketika citra mengalami gangguan.

------------------------------------------------------------------------

## Catatan

README ini merangkum metode dan hasil yang dilaporkan dalam paper.
Parameter, jumlah data, dan nilai evaluasi mengikuti isi paper tersebut.
