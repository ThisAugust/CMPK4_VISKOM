"""Regenerate two standalone Kaggle notebooks from the shared source files."""
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip().splitlines(True)}


def code(text, hidden=False):
    return {"cell_type": "code", "metadata": {"jupyter": {"source_hidden": hidden}},
            "source": textwrap.dedent(text).strip().splitlines(True), "execution_count": None, "outputs": []}


def embedded(name):
    return code(f"%%writefile {name}\n" + (ROOT / name).read_text(encoding="utf-8"), hidden=True)


def setup(files):
    cells = [code('''
        from pathlib import Path
        import os, sys, subprocess, json
        WORK = Path('/kaggle/working/CMPK4_VISKOM') if Path('/kaggle').exists() else Path.cwd() / 'kaggle_run'
        WORK.mkdir(parents=True, exist_ok=True)
        os.chdir(WORK)
        if str(WORK) not in sys.path:
            sys.path.insert(0, str(WORK))
        os.environ['USE_TF'] = '0'
        os.environ['USE_FLAX'] = '0'
        print('Folder kerja:', WORK)
    ''')]
    cells += [embedded(name) for name in files]
    cells += [embedded("requirements.txt"), code('''
        # Jalankan pada sesi Kaggle yang baru. Internet ON untuk instalasi/unduhan pertama.
        INSTALL_DEPENDENCIES = True
        if INSTALL_DEPENDENCIES:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
        from inpainting import environment_info
        print(json.dumps(environment_info(), indent=2))
    ''')]
    return cells


def write(name, cells):
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:03d}"
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python", "version": "3.10"}}}
    (ROOT / name).write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


common_explanation = '''
**Tidak ada training, epoch, atau pembagian train/test.** Foto pribadi adalah data evaluasi.
Telea adalah algoritma klasik; LaMa dan SD menggunakan bobot pretrained.
`SD_STEPS` adalah jumlah langkah inferensi, bukan epoch. Default 30; 8 dapat dipakai untuk percobaan cepat.
Ketiga metode dijalankan bergantian pada satu GPU, bukan memuat semuanya bersamaan.
'''


def main():
    cells = [md('''
        # CPMK 4 — Eksperimen Inpainting untuk Object Removal
        **NRP 5054241046 · Track I · Telea / LaMa / SD 1.5 Inpainting**

        1. Import notebook ini ke Kaggle, aktifkan **GPU** dan **Internet**.
        2. Siapkan minimal 10 set. Pasangkan `raw/foto01.jpg` (asli dengan EXIF),
           `Edited/foto01.png` (salinan dengan koin), dan `nrp/foto01_nrp.jpg` (NRP dan tanggal).
        3. Isi bagian **Pengaturan data**: path dataset, foto bertekstur, dan struktur.
        4. Lihat preview crop/mask, kemudian jalankan eksperimen. Commit HIPOTESIS.md sebelum eksperimen.

        Notebook ini mandiri: sel kode pendukung menulis skrip yang dibutuhkan. Tidak perlu clone GitHub.
        Mask persegi 10%, 25%, dan 40% diterapkan pada foto dengan koin.
        PSNR, SSIM, dan LPIPS memakai foto asli sebagai acuan.
        File asli tidak diubah. Izin orang dalam foto harus dicatat di README.
    '''), md(common_explanation), md("## 1. Setup\nSel kode pendukung dapat dibuka untuk dipelajari saat persiapan viva.")]
    cells += setup(["inpainting.py", "experiments.py", "run_all.py", "demo.py"])
    cells += [md('''
        ## 2. Pengaturan data
        `DATA_ROOT` menunjuk ke folder yang langsung berisi `raw/`, `Edited/`, dan `nrp/`.
        Nama dasar editan sama dengan aslinya. Tambahkan `_nrp` pada frame pendamping.
        Ekspor editan sebagai PNG pada ukuran dan orientasi foto asli, tanpa crop, resize, atau perubahan warna.
        Isi minimal 2 nama foto asli di `TEXTURE_FILES` dan 1 nama di `STRUCTURE_FILES`.
        Jika memakai prompt, deskripsikan latar yang terlihat di luar mask dan tetapkan sebelum melihat hasil.
    '''), code('''
        DATA_ROOT = Path('/kaggle/input/GANTI-NAMA-DATASET')
        SD_STEPS = 30                         # langkah inferensi: bisa 8, 30, 45, dst.
        RUN_NAME = 'experiment_coin_steps30'  # ganti nama jika parameter/data berubah
        MODEL_DIR = WORK / 'pretrained'       # bobot disimpan sebagai output Kaggle
        TEXTURE_FILES = []                    # contoh: ['rumput.jpg', 'paving.jpg']
        STRUCTURE_FILES = []                  # contoh: ['gedung.jpg']
        PROMPTS = {}                         # contoh: {'jalan.jpg': 'empty asphalt road'}
        CENTERS = {}                         # contoh: {'gedung.jpg': (0.5, 0.45)}; koordinat pada crop

        config = {
            'data_root': str(DATA_ROOT), 'require_edited': True,
            'manifest': str(WORK / 'data' / 'manifest.csv'),
            'output_dir': str(WORK / 'outputs' / RUN_NAME), 'model_dir': str(MODEL_DIR),
            'image_size': 512, 'mask_ratios': [0.10, 0.25, 0.40],
            'methods': ['telea', 'lama', 'sd'], 'seed': 46, 'telea_radius': 3,
            'sd_steps': SD_STEPS, 'sd_guidance': 7.5, 'sd_offload': True,
            'sd_revision': 'main', 'device': 'cuda', 'offline': False,
            'validate_assignment': True, 'ablation_radii': [1, 3, 5, 7], 'survey_ratio': 0.25,
        }
        from experiments import make_manifest
        manifest = make_manifest(DATA_ROOT, config['manifest'], TEXTURE_FILES, STRUCTURE_FILES,
                                 PROMPTS, CENTERS, require_edited=config['require_edited'])
        Path('config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        display(manifest)
    '''), md('''
        ## 3. Preview foto dan mask (belum menjalankan model)
        Eksperimen memakai center crop persegi lalu resize 512×512 untuk semua metode.
        Taruh koin di permukaan kosong dekat tengah agar masuk sepenuhnya ke mask 10%,
        termasuk bayangannya. Gunakan pusat yang sama untuk ketiga ukuran mask.
        Pastikan minimal dua foto punya area bertekstur di dalam mask dan minimal satu mask 40% memotong
        struktur seperti marka jalan atau tepi trotoar. Jika koin tidak tepat di tengah, isi `CENTERS`
        dengan koordinat koin (x, y) pada crop persegi, dalam rentang 0–1.
        Pusat mask harus cukup jauh dari tepi untuk menampung mask 40%.
        Preview memeriksa ukuran pasangan dan penempatan koin. Selisih ekspor hingga 4 dari 255 per kanal
        pada crop diabaikan saat memeriksa area di luar mask 10%.
        Pemeriksaan EXIF dan frame pendamping membantu audit, tetapi isi kertas/izin tetap diperiksa sendiri.
    '''), code('''
        from experiments import load_experiment_images
        from inpainting import square_mask, masked_input, save_grid
        from IPython.display import Image as ShowImage, display
        for row in manifest.to_dict('records'):
            reference, edited, _ = load_experiment_images(config, row)
            masks = [square_mask(edited.shape, ratio, (row['center_x'], row['center_y']))
                     for ratio in config['mask_ratios']]
            preview = WORK / 'previews' / f"{row['id']}.png"
            save_grid(preview, [reference, edited] + [masked_input(edited, m) for m in masks],
                      ['Foto acuan', 'Foto dengan koin', 'Mask 10%', 'Mask 25%', 'Mask 40%'])
            print(row['id'], row['image'], row['edited_image'])
            display(ShowImage(filename=str(preview), width=1000))
    '''), md('''
        ## 4. Jalankan seluruh eksperimen
        **3 mask × 3 metode per foto**, ditambah ablation radius Telea 1/3/5/7 pada mask 25%.
        Perintah ini juga bisa dijalankan di terminal: `python run_all.py`.
        Download/model loading dan satu warm-up tidak masuk waktu per citra. Metrik dihitung terpisah.
        Jika sesi terputus, jalankan lagi dengan data, kode, dan konfigurasi yang sama; hasil yang sudah lengkap dilewati.
        Folder output baru diperlukan jika parameter/data/kode berubah.
    '''), code('''
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Aktifkan GPU Kaggle sebelum menjalankan seluruh eksperimen.')
        subprocess.run([sys.executable, 'run_all.py'], check=True)
    '''), md('''
        ## 5. Tabel, grid, zoom, dan grafik ablation
        PSNR/SSIM lebih tinggi berarti lebih mirip acuan; LPIPS lebih rendah berarti lebih mirip secara perseptual.
        `*_mask` memakai crop yang tepat sama dengan mask persegi, bukan seluruh citra yang dihitamkan.
        `*_full` memakai seluruh citra. Piksel di luar mask dipertahankan identik pada semua metode.
        Gambar baru untuk object removal tanpa foto latar bersih tidak diberi metrik ground truth palsu.
    '''), code('''
        import pandas as pd
        OUT = Path(config['output_dir'])
        display(pd.read_csv(OUT / 'summary.csv'))
        display(pd.read_csv(OUT / 'ablation_summary.csv'))
        display(ShowImage(filename=str(OUT / 'ablation_graph.png'), width=1000))
        # Semua grid tersedia di outputs/<RUN_NAME>/grids; tampilkan beberapa di sini.
        for grid in sorted((OUT / 'grids').glob('*.png'))[:3]:
            print(grid.stem)
            display(ShowImage(filename=str(grid), width=1100))
    '''), md('''
        ## 6. Responden dan kasus gagal — setelah hasil tersedia
        Bagikan folder `survey/R01` sampai `R05` ke **5 responden**. Masing-masing memilih A/B/C.
        Urutan gambar dan metode diacak. **Jangan bagikan `private_key.csv`.**
        Isi `survey/votes.csv` dengan jawaban asli, lalu jalankan sel ini lagi untuk merekap.
        Pilih sendiri minimal 3 kasus gagal dari grid. Kode hanya menyalin gambar + zoom;
        penyebab, perbaikan, interpretasi ablation, dan perbandingan hipotesis ditulis oleh mahasiswa.
    '''), code('''
        from experiments import summarize_votes, export_failure_images
        display(summarize_votes(OUT))
        print((OUT / 'survey' / 'status.json').read_text())
        FAILURE_CASE_IDS = []  # isi setelah melihat hasil, misalnya ['foto01_mask40', ...]
        if FAILURE_CASE_IDS:
            print(export_failure_images(OUT, FAILURE_CASE_IDS))
    '''), md('''
        ## 7. Simpan untuk demo berikutnya
        Simpan versi notebook beserta output Kaggle. Folder `CMPK4_VISKOM/pretrained` berisi:
        - `big-lama.pt`: bobot LaMa, format TorchScript.
        - `sd15_inpainting/`: bobot/config/tokenizer SD yang dapat dimuat lagi.
        - `sd15_source.json`: sumber dan revision checkpoint SD.
        - `torch_cache/`: cache bobot LPIPS untuk evaluasi ulang.

        **Ini bobot pretrained yang disalin, bukan hasil training baru.**
        `hf_cache/` hanyalah cache download tambahan; tidak diperlukan untuk notebook demo.
        Buka `02_Demo_Gambar_Baru_Kaggle.ipynb`, tambahkan output ini sebagai input Kaggle,
        lalu arahkan `MODEL_DIR` ke folder `pretrained`.
        Mode offline hanya mencakup pemuatan bobot; dependensi Python tetap harus sudah terpasang.
    '''), code('''
        # Simpan versi paket yang benar-benar dipakai untuk reproduksi.
        with open(OUT / 'pip_freeze.txt', 'w', encoding='utf-8') as stream:
            subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, check=True)
        print('Hasil:', OUT)
        print('Bobot demo:', MODEL_DIR)
        print('Foto asli tetap berada di:', DATA_ROOT / 'raw')
    '''), md('''
        ## Ringkas arsitektur untuk dipelajari
        **Telea:** mengisi dari batas area hilang dengan informasi piksel di sekitarnya; radius menentukan lingkungan yang dipertimbangkan.

        **LaMa:** jaringan inpainting dengan Fast Fourier Convolutions, menggabungkan pemrosesan lokal dan konteks global melalui domain frekuensi. Dipakai lewat ekspor TorchScript big-LaMa; bukan melatih arsitektur baru.

        **SD 1.5 Inpainting:** VAE mengubah citra menjadi latent, CLIP mengodekan prompt, lalu U-Net melakukan denoising bertahap. Input U-Net khusus inpainting memiliki 9 kanal: 4 latent ber-noise + 4 latent gambar bermask + 1 mask. Scheduler mengatur langkah denoising; VAE mendekode hasil. Banyaknya langkah inferensi bukan jumlah epoch.

        Referensi: [OpenCV Telea](https://docs.opencv.org/4.13.0/d7/d8b/group__photo__inpaint.html),
        [LaMa](https://github.com/advimman/lama), [ekspor LaMa](https://github.com/enesmsahin/simple-lama-inpainting),
        [SD Inpainting](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/inpaint),
        [LPIPS](https://github.com/richzhang/PerceptualSimilarity).
    ''')]
    write("01_Eksperimen_Inpainting_Kaggle.ipynb", cells)

    cells = [md('''
        # Demo Object Removal — Kaggle
        **NRP 5054241046 · Telea / LaMa / SD 1.5 Inpainting**

        Notebook ini berdiri sendiri. Tidak memerlukan data eksperimen atau train/test split.
        Aktifkan GPU untuk LaMa/SD. Internet diperlukan untuk instalasi pertama atau jika bobot belum ada.
        Tambahkan foto/mask baru melalui input Kaggle; masukkan path-nya di bagian **Input demo**.
        Untuk memakai bobot lama, tambahkan output eksperimen sebagai input Kaggle dan ubah `MODEL_DIR`.
    '''), md(common_explanation)]
    cells += setup(["inpainting.py", "demo.py"])
    cells += [md('''
        ## Input demo — bagian yang diubah saat dosen memberi gambar baru
        Mask harus berukuran sama dengan foto: **putih = diisi, hitam = dipertahankan**.
        Saat live demo, masukkan path citra dan mask baru dari dosen. Untuk latihan, buat mask PNG
        yang menutup seluruh benda. Sertakan bayangannya jika juga ingin dihapus.
        Untuk sekadar mencoba mask persegi otomatis, kosongkan `MASK_PATH`.
        Foto demo tidak dicrop: rasio aspek dipertahankan dan hasil dikembalikan ke ukuran asli.
        `PROMPT` menjelaskan latar pengganti, misalnya "empty asphalt road, matching surrounding pavement".
        Grid menampilkan foto sebelum penghapusan, input bermask, dan hasil tiap metode beserta zoom.
    '''), code('''
        IMAGE_PATH = '/kaggle/input/GANTI-DATASET-DEMO/gambar_baru.jpg'
        MASK_PATH = ''                   # isi path mask dosen; kosong = persegi otomatis
        METHOD = 'all'                   # 'telea', 'lama', 'sd', atau 'all'
        PROMPT = 'empty asphalt road, matching the surrounding pavement'
        TELEA_RADIUS = 3                 # ubah misalnya menjadi 7 saat diminta
        SD_STEPS = 30                    # bisa 8 / 30 / 45; bukan epoch
        SD_GUIDANCE = 7.5
        SQUARE_RATIO = 0.25              # hanya jika MASK_PATH kosong
        CENTER = (0.5, 0.5)
        SEED = 46

        MODEL_DIR = WORK / 'pretrained'
        # Untuk bobot dari sesi sebelumnya: ganti dengan path aktual input Kaggle, misalnya:
        # MODEL_DIR = Path('/kaggle/input/OUTPUT-EKSPERIMEN/CMPK4_VISKOM/pretrained')
        OFFLINE_WEIGHTS = False          # True jika kedua bobot sudah tersedia di MODEL_DIR
        config = {'model_dir': str(MODEL_DIR), 'offline': OFFLINE_WEIGHTS,
                  'device': 'cuda' if METHOD != 'telea' else 'cpu', 'image_size': 512,
                  'seed': SEED, 'telea_radius': TELEA_RADIUS, 'sd_steps': SD_STEPS,
                  'sd_guidance': SD_GUIDANCE, 'sd_offload': True}
    '''), code('''
        from demo import demo_image
        from IPython.display import Image as ShowImage, display
        import time
        # Folder unik agar tiap percobaan parameter tersimpan terpisah.
        DEMO_OUT = WORK / 'outputs' / f"demo_{time.time_ns()}"
        comparison = demo_image(IMAGE_PATH, MASK_PATH or None, config=config,
                                method=METHOD, prompt=PROMPT, output_dir=DEMO_OUT,
                                square_ratio=SQUARE_RATIO, center=CENTER)
        display(ShowImage(filename=str(comparison), width=1100))
        print('Output dan parameter:', DEMO_OUT)
    '''), md('''
        ## Membandingkan perubahan satu parameter
        Opsional: contoh paling cepat adalah **radius Telea 3 vs 7** dengan foto dan mask yang sama.
        Pilih `COMPARE_METHOD='sd'` untuk membandingkan langkah SD 8 vs 30, dengan seed/prompt tetap.
        Jangan mengganti gambar, mask, dan parameter lain saat menjelaskan dampak parameter tersebut.
    '''), code('''
        RUN_PARAMETER_COMPARISON = False
        COMPARE_METHOD = 'telea'  # 'telea' atau 'sd'
        if RUN_PARAMETER_COMPARISON:
            parameter = 'telea_radius' if COMPARE_METHOD == 'telea' else 'sd_steps'
            values = [3, 7] if COMPARE_METHOD == 'telea' else [8, 30]
            for value in values:
                trial = {**config, parameter: value,
                         'device': 'cpu' if COMPARE_METHOD == 'telea' else 'cuda'}
                path = demo_image(IMAGE_PATH, MASK_PATH or None, config=trial,
                                  method=COMPARE_METHOD, prompt=PROMPT,
                                  output_dir=DEMO_OUT / f'{parameter}_{value}',
                                  square_ratio=SQUARE_RATIO, center=CENTER)
                print(parameter, '=', value)
                display(ShowImage(filename=str(path), width=900))
    '''), md('''
        ## Versi terminal
        Skrip `demo.py` dibuat oleh notebook dan juga tersedia di repositori:

        ```bash
        python demo.py --image gambar_baru.jpg --mask mask_baru.png --method all --prompt "empty road" --steps 30
        python demo.py --image gambar_baru.jpg --mask mask_baru.png --method telea --radius 7
        ```

        Untuk memuat bobot tersimpan tambahkan `--model-dir PATH_PRETRAINED --offline`.
        Perintah demo tidak menjalankan training atau eksperimen dataset.
        Gambar hasil inpainting bukan file model. Gunakan `big-lama.pt` dan `sd15_inpainting/`
        untuk pemrosesan foto lain. Tanpa ground truth latar bersih, demo tidak menghitung PSNR/SSIM/LPIPS.
    ''')]
    write("02_Demo_Gambar_Baru_Kaggle.ipynb", cells)


if __name__ == "__main__":
    main()
