# CMPK4_VISKOM

## Foto yang perlu disiapkan

Siapkan minimal 10 set foto. Gunakan nama dasar yang sama untuk foto asli dan salinan dengan koin.

- `data/raw/foto01.jpg` memuat foto asli dengan EXIF.
- `data/Edited/foto01.png` memuat foto dengan koin pada ukuran dan orientasi yang sama. Letakkan koin dan bayangannya di dalam mask 10% pada crop tengah.
- `data/nrp/foto01_nrp.jpg` memuat frame NRP dan tanggal di lokasi yang sama.

Siapkan minimal dua foto dengan tekstur di area mask dan satu foto dengan garis atau tepi yang terpotong oleh mask 40%.

## Jalankan di Kaggle

1. Import `01_Eksperimen_Inpainting_Kaggle.ipynb`, aktifkan GPU dan Internet.
2. Tambahkan dataset pribadi yang berisi folder `raw/`, `Edited/`, dan `nrp/`.
3. Isi `DATA_ROOT`, `TEXTURE_FILES`, dan `STRUCTURE_FILES`. Periksa posisi mask di sel preview dan ubah `CENTERS` bila perlu. Tetapkan prompt melalui `PROMPTS`.
4. Jalankan seluruh notebook. Sel yang memanggil `run_all.py` menjalankan eksperimen. Sel `RESULTS_RUN_NAME` menampilkan hasil dari folder run yang dipilih.
5. Simpan versi notebook beserta output. Folder `CMPK4_VISKOM/pretrained` dapat digunakan lagi untuk demo.

Sel setup memasang dependensi dari `requirements.txt`. Jika runtime telah mengimpor versi paket yang berbeda, restart sesi setelah instalasi.

## Demo gambar baru

Import `02_Demo_Gambar_Baru_Kaggle.ipynb`. Isi `IMAGE_PATH`, `MASK_PATH`, `METHOD`, dan `PROMPT`. Mask PNG harus seukuran foto setelah orientasi EXIF. Gunakan putih untuk area yang akan diisi dan hitam untuk area yang dipertahankan. Kosongkan `MASK_PATH` untuk memakai mask persegi otomatis. Hasil demo tersimpan di `comparison.png`.

Untuk memakai bobot tersimpan, tambahkan output eksperimen sebagai input Kaggle, arahkan `MODEL_DIR` ke folder `pretrained`, dan aktifkan `OFFLINE_WEIGHTS`. Folder tersebut memuat `big-lama.pt` dan `sd15_inpainting/`.

## Reproduksi melalui terminal

Pasang dependensi dengan `python -m pip install -r requirements.txt`. Salin manifest yang dibuat notebook ke `data/manifest.csv`, lalu cek `config.json` dan samakan parameter dengan run Kaggle. Jalankan dari root repositori.

```bash
python run_all.py
python demo.py --image gambar_baru.jpg --mask mask_baru.png --method all --prompt "empty road" --steps 30
python demo.py --image gambar_baru.jpg --mask mask_baru.png --method telea --radius 7
```

## Hasil

Folder `outputs/<nama_run>/` memuat `metrics.csv`, `summary.csv`, `case_errors.csv`, `grids/`, hasil ablation, dan gambar penilaian. Foto asli menjadi acuan PSNR, SSIM, dan LPIPS untuk mask 10%, 25%, dan 40%. Kolom `scored_cases` menunjukkan jumlah kasus per rata-rata.

Lanjutkan run dengan data, kode, dan konfigurasi yang sama. Gunakan nama output baru jika salah satunya berubah. Untuk mengulang dengan revisi SD yang sama, isi `sd_revision` dengan revisi dari `model_sd.json`.

Sel **06 Rating Images** mengekspor dua PNG per kasus mask 25% yang memiliki hasil ketiga metode. Pilih gambar dari `rating/google_forms/` untuk Google Forms dan gunakan pasangan di `rating/named/` untuk mencocokkan label dengan model. A adalah Telea, B adalah LaMa, dan C adalah Stable Diffusion.

## Regenerasi notebook

Jalankan `python tools/build_notebooks.py` setelah mengedit modul Python atau template notebook.
