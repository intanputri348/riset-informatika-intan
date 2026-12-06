## 3. Riset Gap (Research Gap) Penelitian Terdahulu

Penelitian ini dilatarbelakangi oleh perlunya mengetahui kinerja model klasifikasi dalam menghadapi perubahan kualitas citra, mengingat hasil evaluasi yang tinggi pada citra normal belum tentu mencerminkan ketahanan model ketika menerima citra dengan gangguan visual.

1. **Pengembangan Model CNN untuk Klasifikasi Penyakit Daun Padi:**
   - Sejumlah penelitian telah memanfaatkan arsitektur CNN untuk mengenali penyakit daun padi dan menunjukkan hasil klasifikasi yang cukup baik. Ning et al. (2023), misalnya, membandingkan beberapa arsitektur CNN dan melaporkan akurasi hingga 94,33% menggunakan DenseNet121 serta 98,8% menggunakan AlexNet dengan transfer learning.
   - Penelitian Anggiratih et al. (2021) menerapkan EfficientNet-B3 untuk mengidentifikasi bacterial leaf blight dan brown spot dengan pendekatan transfer learning, sedangkan Bhujel dan Shakya (2022) menggunakan arsitektur yang sama untuk mengklasifikasikan empat kategori daun padi.
   - Meskipun penelitian tersebut memperlihatkan potensi EfficientNet-B3 dalam klasifikasi penyakit daun padi, pengujian terhadap kinerja model dalam mempertahankan kinerja ketika citra mengalami gangguan visual masih perlu diperhatikan.

2. **Keterbatasan Evaluasi Model pada Citra Terdegradasi:**
   - Kinerja model yang diperoleh dari citra tanpa gangguan belum sepenuhnya menggambarkan kemampuannya dalam menghadapi perubahan kualitas citra.
   - Wang et al. (2024) membahas ketahanan model computer vision terhadap berbagai jenis *common corruptions*, yang menunjukkan pentingnya mengevaluasi model pada kondisi masukan yang tidak ideal.
   - Gangguan seperti Gaussian Noise dan Gaussian Blur dapat mengubah informasi visual pada citra, sehingga berpotensi memengaruhi proses pengenalan karakteristik penyakit dan hama daun padi.

3. **Pengujian Robustness pada Klasifikasi Penyakit Daun Padi:**
   - Penelitian Singh et al. (2026) telah mengevaluasi klasifikasi penyakit daun padi menggunakan ResNet-34 yang dikombinasikan dengan Convolutional Block Attention Module (CBAM). Pengujian dilakukan pada citra normal serta citra yang mengalami Gaussian Noise dan Gaussian Blur menggunakan dataset PaddyDoctor.
   - Penelitian tersebut menjadi salah satu acuan bahwa evaluasi klasifikasi penyakit daun padi perlu mempertimbangkan kondisi citra terdegradasi, tidak hanya berdasarkan hasil pengujian pada citra normal.
   - Berdasarkan penelitian terdahulu yang dibahas dalam paper ini, evaluasi kinerja EfficientNet-B3 terhadap Gaussian Noise dan Gaussian Blur pada dataset yang terdiri atas lima kelas penyakit dan hama daun padi masih menjadi aspek yang perlu dikaji lebih lanjut.

**Fokus kontribusi penelitian:** Mengevaluasi kinerja EfficientNet-B3 dalam mengidentifikasi lima kelas penyakit dan hama daun padi pada citra normal maupun citra terdegradasi akibat Gaussian Noise dan Gaussian Blur. Pengujian dilakukan pada lima tingkat keparahan untuk setiap jenis gangguan guna menganalisis perubahan kinerja model berdasarkan accuracy, precision, recall, dan macro F1-score.

---

## Peluang Pengembangan

Berdasarkan hasil kajian penelitian terdahulu, terdapat beberapa aspek yang dapat dikembangkan dan dievaluasi dalam penelitian ini, yaitu:

1. **Penerapan EfficientNet-B3:** Menggunakan arsitektur EfficientNet-B3 dengan pendekatan transfer learning melalui tahapan *feature extraction* dan *fine-tuning* untuk mengidentifikasi lima kategori penyakit dan hama daun padi.

2. **Pengujian terhadap Common Corruptions:** Mengevaluasi ketahanan model terhadap dua jenis gangguan citra, yaitu Gaussian Noise dan Gaussian Blur, dengan menerapkan lima tingkat keparahan pada masing-masing gangguan.

3. **Analisis Perubahan Kinerja Model:** Membandingkan hasil klasifikasi pada citra normal dengan citra terdegradasi untuk mengetahui besarnya penurunan kinerja akibat perbedaan jenis dan tingkat keparahan gangguan.

4. **Evaluasi Berdasarkan Metrik dan Kelas:** Menggunakan accuracy, precision, recall, macro F1-score, dan confusion matrix untuk mengamati perubahan hasil prediksi, termasuk kemampuan model dalam mengenali setiap kelas ketika kualitas citra mengalami penurunan.
