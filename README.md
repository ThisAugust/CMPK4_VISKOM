# CMPK4_VISKOM

Tugas CPMK 4 Visi Komputer EA234503. Arvito Rajapandya Natlysandro, NRP **5054241046**.

## Penugasan NRP 046

| Digit | Aturan | Implementasi |
| --- | --- | --- |
| D1 = 6 | Genap | Track I (Inpainting). Telea sebagai baseline klasik dan LaMa sebagai baseline deep learning. |
| D2 = 4 | `4 mod 3 = 1` | Stable Diffusion 1.5 Inpainting sebagai metode deep kedua. |
| D3 = 0 | `0 mod 3 = 0` | Mask persegi dengan rasio luas 10%, 25%, dan 40%. |

## Data personal dan izin foto

- [Foto asli](data/raw/) berisi 11 foto milik sendiri dengan EXIF. Foto asli dipakai sebagai acuan.
- [Frame NRP](data/nrp/) berisi 11 foto pendamping dengan NRP dan tanggal pada lokasi yang sama. Tidak ada wajah orang yang dapat dikenali pada foto evaluasi.
- [Foto editan](data/Edited/) berisi salinan dengan aset koin Rp500 TE 2016 yang ditempel dalam mask 10% pada crop tengah. [Sumber desain koin, Bank Indonesia](https://www.bi.go.id/id/rupiah/gambar-uang/Detail-Uang.aspx?Bahan=Logam&ID=2)
- Manifest memasangkan ketiga jenis file dan menyimpan pusat mask serta prompt yang dipakai. `foto05` dan `foto07` adalah contoh tekstur. Mask 40% pada `foto11` memotong garis nat. [Manifest](data/manifest.csv)
- Arsip survei berisi respons Google Forms tanpa kolom nama dan pemetaan metode per pertanyaan. Posisi metode A/B/C tetap sepanjang pengumpulan ini. Ada 11 responden dan 110 suara hingga 20 Desember 2026. [Data survei](data/survey/)

## Reproduksi melalui terminal

Clone repo dengan akun GitHub yang punya akses. Jalankan dari root repo. Manifest dan berkas data sudah tersedia setelah clone.

```bash
python -m pip install -r requirements.txt
python run_all.py --check-data
python run_all.py
```

`--check-data` memvalidasi manifest, EXIF, pasangan frame NRP, dan salinan input tanpa unduh bobot. Jalankan eksperimen penuh di lingkungan GPU CUDA seperti Kaggle. Akses internet diperlukan untuk instalasi dan unduhan pertama. Kode menyimpan bobot model di `pretrained/`.

Konfigurasi utama memakai seed 46, crop 512 × 512, SD 30 langkah dengan guidance 7,5, dan radius Telea 1, 3, 5, dan 7 untuk ablation. Revisi SD dipatok ke versi yang dipakai di Kaggle. Waktu inferensi bergantung pada perangkat. Untuk konfigurasi berbeda, gunakan `python run_all.py --config <file.json>` dengan folder output baru. [Versi paket dan perangkat run referensi](results/reference/environment.json)

## Jalankan di Kaggle

1. Import `01_Eksperimen_Inpainting_Kaggle.ipynb`, aktifkan GPU dan internet.
2. Tambahkan folder `data/` dari repo sebagai dataset pribadi. Folder ini berisi `raw/`, `Edited/`, `nrp/`, `manifest.csv`, dan `survey/`.
3. Isi `DATA_ROOT` dengan lokasi folder itu di Kaggle. Notebook memakai manifest yang tersedia. Untuk dataset lama yang belum punya manifest, notebook membuatnya dari pengaturan `TEXTURE_FILES`, `STRUCTURE_FILES`, `PROMPTS`, dan `CENTERS`.
4. Jalankan seluruh notebook. Sel Results menampilkan hasil eksperimen, dan sel Save Outputs menampilkan lokasi hasil serta bobot demo.

Sel setup memasang paket dari `requirements.txt`. Jika sesi sudah mengimpor versi paket yang berbeda, restart sesi setelah instalasi.

## Demo gambar baru

Import `02_Demo_Gambar_Baru_Kaggle.ipynb`. Isi `IMAGE_PATH`, `MASK_PATH`, `METHOD`, dan `PROMPT`. Mask PNG harus seukuran foto setelah orientasi EXIF. Putih berarti isi, hitam berarti pertahankan. Kosongkan `MASK_PATH` untuk memakai mask persegi otomatis. Hasil tersimpan di `comparison.png`.

Untuk memakai bobot tersimpan, tambahkan output eksperimen sebagai input Kaggle, arahkan `MODEL_DIR` ke folder `pretrained`, dan aktifkan `OFFLINE_WEIGHTS`. Folder tersebut memuat `big-lama.pt` dan `sd15_inpainting/`.

```bash
python demo.py --image gambar_baru.jpg --mask mask_baru.png --method all --prompt "empty road" --steps 30
python demo.py --image gambar_baru.jpg --mask mask_baru.png --method telea --radius 7
```

## Hasil dan bukti

`outputs/experiment_coin/` memuat waktu inferensi, PSNR, SSIM, dan LPIPS pada wilayah mask dan seluruh citra, grid dan zoom, serta grafik ablation dan survei. `summary.csv` merangkum seluruh kasus berskor. `summary_survey10.csv` memakai 10 foto yang sama untuk setiap metode dan rasio, sehingga tiap baris memiliki `scored_cases = 10`.

Pada run referensi, safety checker SD 1.5 menandai `foto04_mask25`. Ada 98 hasil berskor dari 99 percobaan. Survei dan tabel perbandingan mengecualikan `foto04`. Ablation Telea mencakup 11 foto. Arsip memuat CSV run Kaggle, log error, provenance model, serta grid untuk kasus yang dibahas dalam presentasi. [Arsip hasil](results/reference/)

Jalankan `python report.py` untuk menghitung ulang ringkasan 10 foto dan suara dari arsip tanpa inferensi GPU. Hasil ditulis ke `outputs/recheck/`. Sel **06 Rating Images** pada notebook mengekspor panel anonim dan panel berlabel metode agar pilihan A/B/C dapat dicocokkan kembali.

Bukti proses tersedia di [LOGBOOK.md](LOGBOOK.md), [HIPOTESIS.md](HIPOTESIS.md), dan [AI_DECLARATION.md](AI_DECLARATION.md). PDF, PPTX, dan tautan video dikumpulkan terpisah lewat myITS Classroom.

## Regenerasi notebook

Jalankan `python tools/build_notebooks.py` setelah mengedit modul Python atau template notebook.
