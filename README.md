# CMPK4_VISKOM

Tugas individu CPMK 4 — Visi Komputer.

NRP **5054241046**: D1=6 (Track I), D2 mod 3=1 (model deep kedua), D3 mod 3=0 (mask persegi 10/25/40%).
Metode: **Telea, LaMa pretrained, Stable Diffusion 1.5 Inpainting**. Skenario: object removal di jalan kampus.
Tidak ada training/epoch; `sd_steps` adalah jumlah langkah inferensi.

## Foto yang perlu disiapkan

Untuk eksperimen wajib, siapkan **minimal 10 foto utuh dan 10 frame NRP + tanggal**. Tiap frame pendamping diambil di lokasi yang sama dengan foto pasangannya. Simpan file asli beserta EXIF di `data/raw/`, misalnya `data/raw/photos/jalan01.jpg` dan `data/raw/nrp/jalan01_nrp.jpg`. Gunakan foto utuh jalan kampus dengan latar yang ingin direkonstruksi. Siapkan minimal dua foto dengan wilayah mask bertekstur (misalnya rumput dan paving) dan minimal satu kasus mask besar yang memotong struktur (misalnya marka atau tepi trotoar).

Eksperimen menutup area pada foto utuh dengan mask persegi seluas 10%, 25%, dan 40%, lalu memakai foto sebelum dimask sebagai acuan. Sepuluh foto utuh sudah menjadi ground truth untuk 30 masukan bermask. Skenario penghapusan benda ditunjukkan melalui demo terpisah yang menerima foto berobjek dan mask. Saat live demo, citra dan mask baru berasal dari dosen. Untuk latihan sendiri, satu foto berobjek dan satu mask PNG sudah cukup.

## Jalankan di Kaggle

1. Import `01_Eksperimen_Inpainting_Kaggle.ipynb`, aktifkan GPU dan Internet.
2. Tambahkan dataset pribadi yang berisi folder `raw/photos/` dan `raw/nrp/`.
3. Di bagian Pengaturan data, isi `DATA_ROOT`, minimal dua `TEXTURE_FILES`, dan satu `STRUCTURE_FILES`. Periksa lokasi mask di preview. Lihat apakah mask 40% memotong garis atau tepi pada foto struktur. Ubah `CENTERS` jika perlu.
4. Tetapkan prompt per foto bila digunakan dan commit `HIPOTESIS.md` sebelum eksperimen. Jalankan seluruh notebook.
5. Simpan versi notebook beserta output. Folder `CMPK4_VISKOM/pretrained` dapat digunakan lagi untuk demo.

Notebook sudah memuat kode pendukung; tidak perlu clone repositori. Dependensi dipasang melalui `requirements.txt`. Jika runtime telah mengimpor versi paket yang berbeda, restart sesi setelah instalasi.

## Demo gambar baru

Import `02_Demo_Gambar_Baru_Kaggle.ipynb`. Isi `IMAGE_PATH`, `MASK_PATH`, `METHOD`, dan `PROMPT`. Gunakan pasangan citra dan mask dari dosen saat live demo. Untuk latihan object removal, mask PNG harus seukuran foto setelah orientasi EXIF. Warnai objek yang akan dihapus dengan putih dan area lain dengan hitam. Isi `PROMPT` dengan latar yang diinginkan untuk SD. `comparison.png` menampilkan foto sebelum penghapusan, masukan bermask, dan hasil tiap metode beserta zoom. Mask yang dikosongkan akan memakai persegi otomatis.

Untuk memakai bobot lama, tambahkan output eksperimen sebagai input Kaggle, arahkan `MODEL_DIR` ke folder `pretrained`, dan aktifkan `OFFLINE_WEIGHTS`. Dependensi harus tetap terpasang. Bobot LaMa adalah `big-lama.pt`; SD berupa folder `sd15_inpainting/`. Gambar hasil bukan file model.

`TELEA_RADIUS` dan `SD_STEPS` dapat diubah saat demo; tersedia contoh membandingkan satu parameter. Foto baru tidak memerlukan training atau manifest eksperimen.

## Reproduksi melalui terminal

Pasang dependensi dengan `python -m pip install -r requirements.txt`. Salin manifest yang dibuat notebook ke `data/manifest.csv`, lalu cek `config.json` dan samakan parameter dengan run Kaggle. Jalankan dari root repositori.

```bash
python run_all.py
python demo.py --image gambar_baru.jpg --mask mask_baru.png --method all --prompt "empty road" --steps 30
python demo.py --image gambar_baru.jpg --mask mask_baru.png --method telea --radius 7
```

Eksperimen memakai salinan center crop 512x512, seed 46, dan mask sama untuk semua metode. Area tersembunyi dihapus sebelum masuk model. Di luar mask, piksel asli dipertahankan. PSNR/SSIM/LPIPS dihitung pada seluruh citra dan crop tepat wilayah mask persegi. Waktu per citra mengecualikan download, loading model, warm-up, metrik, dan penyimpanan. Perangkat, versi paket, hash data/kode, serta sumber bobot dicatat. Reproduksi pada perangkat berbeda dapat menghasilkan selisih numerik.

Output di `outputs/<nama_run>/`: `metrics.csv`, `summary.csv`, `grids/`, `ablation.csv`, `ablation_graph.png`, dan `survey/`. Radius Telea diuji pada 1/3/5/7 piksel. Jika parameter/data/kode berubah, gunakan nama output baru. Untuk mengulang run dengan revision SD yang sama di lingkungan baru, gunakan revision dari `model_sd.json` pada `sd_revision`.

Bagikan hanya folder responden `survey/R01` sampai `R05`; jangan bagikan `private_key.csv`. Isi `votes.csv` dari jawaban asli, lalu `python run_all.py --votes-only`. Pilih sendiri >=3 kasus gagal; notebook menyediakan fungsi menyalin gambar + zoom. Analisis kasus gagal dan perbandingan hipotesis terhadap hasil ditulis sendiri setelah eksperimen.

**Data dan izin:** [isi pernyataan izin orang yang muncul di foto, atau nyatakan tidak ada orang]. Data eksternal hanya pembanding tambahan dengan awalan `ext_`, bukan pengganti 10 foto pribadi. Foto berisi objek bukan acuan latar bersih untuk object removal; contoh tanpa ground truth hanya dinilai secara kualitatif.

Kode sumber notebook berasal dari `inpainting.py`, `experiments.py`, `run_all.py`, dan `demo.py`. Setelah mengedit modul, regenerasi notebook dengan `python tools/build_notebooks.py`. Bobot tidak di-commit; kode mengunduhnya saat diperlukan.

