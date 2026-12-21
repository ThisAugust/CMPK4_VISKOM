"""Regenerate two standalone Kaggle notebooks from the shared source files."""
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def heading(title):
    return {"cell_type": "markdown", "metadata": {}, "source": [f"## {title}"]}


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


def main():
    cells = [heading("01 Setup"), *setup(["inpainting.py", "experiments.py", "report.py", "run_all.py", "demo.py"])]
    cells += [heading("02 Data Configuration"), code('''
        DATA_ROOT = Path('/kaggle/input/datasets/senomynearl/cmpk4-viskom/data')
        SD_STEPS = 30                         # langkah inferensi: bisa 8, 30, 45, dst.
        RUN_NAME = 'cpmk4_reproduksi'         # nama baru untuk inferensi dari awal
        MODEL_DIR = WORK / 'pretrained'       # bobot disimpan sebagai output Kaggle
        TEXTURE_FILES = ['foto05.jpg', 'foto07.jpg']
        STRUCTURE_FILES = ['foto11.jpg']
        shared_prompt = (
            'A seamless, realistic continuation of the surrounding background, '
            'matching its texture, colors, lighting, and lines.'
        )
        PROMPTS = {f'foto{number:02d}.jpg': shared_prompt for number in range(1, 12)}
        CENTERS = {}                         # pusat default (0.5, 0.5) pada crop

        config = {
            'data_root': str(DATA_ROOT), 'require_edited': True,
            'manifest': str(WORK / 'data' / 'manifest.csv'),
            'output_dir': str(WORK / 'outputs' / RUN_NAME), 'model_dir': str(MODEL_DIR),
            'image_size': 512, 'mask_ratios': [0.10, 0.25, 0.40],
            'methods': ['telea', 'lama', 'sd'], 'seed': 46, 'telea_radius': 3,
            'sd_steps': SD_STEPS, 'sd_guidance': 7.5, 'sd_offload': True,
            'sd_revision': '8a4288a76071f7280aedbdb3253bdb9e9d5d84bb', 'device': 'cuda', 'offline': False,
            'validate_assignment': True, 'ablation_radii': [1, 3, 5, 7], 'survey_ratio': 0.25,
        }
        from experiments import load_manifest, make_manifest
        if (DATA_ROOT / 'manifest.csv').is_file():
            config['manifest'] = str(DATA_ROOT / 'manifest.csv')
            manifest, _ = load_manifest(config)
        else:
            manifest = make_manifest(DATA_ROOT, config['manifest'], TEXTURE_FILES, STRUCTURE_FILES,
                                     PROMPTS, CENTERS, require_edited=config['require_edited'])
        survey = DATA_ROOT / 'survey'
        if (survey / 'responses.csv').is_file() and (survey / 'questions.csv').is_file():
            config['survey_dir'] = str(survey)
        Path('config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        display(manifest)
    '''), heading("03 Mask Preview"), code('''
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
    '''), heading("04 Inference"), code('''
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Aktifkan GPU Kaggle sebelum menjalankan seluruh eksperimen.')
        subprocess.run([sys.executable, 'run_all.py'], check=True)
    '''), heading("05 Results"), code('''
        import pandas as pd
        from IPython.display import Image as ShowImage, display
        from experiments import summarize_scores

        RESULTS_RUN_NAME = RUN_NAME
        # Untuk melihat skor run lama, pilih nama foldernya, misalnya 'experiment_coin_steps30_shared_prompt_v2'.
        OUT = Path(config['output_dir']).with_name(RESULTS_RUN_NAME)
        if (OUT / 'summary.csv').is_file():
            display(pd.read_csv(OUT / 'summary.csv'))
        elif (OUT / 'metrics.csv').is_file():
            display(summarize_scores(pd.read_csv(OUT / 'metrics.csv')))
        else:
            print('Belum ada metrik tersimpan di', OUT)

        if (OUT / 'case_errors.csv').is_file():
            errors = pd.read_csv(OUT / 'case_errors.csv')
            if not errors.empty:
                print(f'{len(errors)} percobaan dilewati:')
                display(errors)
        if (OUT / 'ablation_summary.csv').is_file():
            display(pd.read_csv(OUT / 'ablation_summary.csv'))
        if (OUT / 'ablation_graph.png').is_file():
            display(ShowImage(filename=str(OUT / 'ablation_graph.png'), width=1000))
        # Semua grid tersedia di outputs/<RUN_NAME>/grids; tampilkan beberapa di sini.
        for grid in sorted((OUT / 'grids').glob('*.png'))[:3]:
            print(grid.stem)
            display(ShowImage(filename=str(grid), width=1100))
    '''), code('''
        from experiments import export_failure_images
        FAILURE_CASE_IDS = []  # isi setelah melihat hasil, misalnya ['foto01_mask40', ...]
        if FAILURE_CASE_IDS:
            print(export_failure_images(OUT, FAILURE_CASE_IDS))
    '''), heading("06 Rating Images"), code('''
        from IPython.display import Image as ShowImage, display
        from experiments import export_rating_grids

        rating_output = globals().get('OUT', Path(config['output_dir']))
        pairs = export_rating_grids(rating_output)
        if pairs:
            print('Versi dengan nama model:', rating_output / 'rating' / 'named')
            print('Versi Google Forms:', rating_output / 'rating' / 'google_forms')
            for example in pairs[0]:
                display(ShowImage(filename=str(example), width=1200))
        else:
            print('Belum ada kasus lengkap untuk penilaian di', rating_output)
    '''), heading("07 Save Outputs"), code('''
        # Simpan versi paket yang benar-benar dipakai untuk reproduksi.
        run_output = Path(config['output_dir'])
        if run_output.is_dir():
            with open(run_output / 'pip_freeze.txt', 'w', encoding='utf-8') as stream:
                subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, check=True)
        print('Hasil:', run_output)
        print('Bobot demo:', MODEL_DIR)
        print('Foto asli tetap berada di:', DATA_ROOT / 'raw')
    ''')]
    write("01_Eksperimen_Inpainting_Kaggle.ipynb", cells)

    cells = [heading("01 Setup"), *setup(["inpainting.py", "demo.py"])]
    cells += [heading("02 Demo Inputs"), code('''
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
    '''), heading("03 Inference"), code('''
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
    '''), heading("04 Parameter Comparison"), code('''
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
    ''')]
    write("02_Demo_Gambar_Baru_Kaggle.ipynb", cells)


if __name__ == "__main__":
    main()
