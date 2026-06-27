"""Generate the H100/Colab training notebook (writes a valid .ipynb JSON).

Run:  python notebooks/_build_notebook.py
Produces: notebooks/Financial_News_Sentiment_Colab_H100.ipynb

Controls -> GPU check -> Drive mount + env -> git clone -> Colab-safe install -> GPU auto-profile ->
write train_colab.yaml -> sanity-check -> ONE-BUTTON autopilot -> steps -> diagnostics -> test the
trained model -> locate deliverables. Auto-adapts H100/A100/L4/T4.
"""

from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).resolve().parent / "Financial_News_Sentiment_Colab_H100.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


CELLS = []

CELLS.append(md(
    "# Financial News Sentiment + Market Correlation - Colab / H100\n"
    "\n"
    "Classify the sentiment of **financial news** (positive/negative/neutral), aggregate it into a "
    "**sentiment-index time series**, detect shifts, and **correlate** it with a stock-index return "
    "series - observationally, with significance gating. The trainable core is a **FinBERT** classifier "
    "(vs TF-IDF + lexicon baselines); a deterministic agent (D1-D5) abstains on low-confidence articles "
    "and reports a correlation only when it is meaningful.\n"
    "\n"
    "**One button:** run the *Setup* cells, then **ONE-BUTTON AUTOPILOT** (auto-detects H100 -> A100 -> "
    "L4 -> T4), fine-tunes FinBERT, evaluates vs baselines, runs the analysis, and writes `report.pdf` + "
    "`slides.pptx` + a submission bundle to your Drive.\n"
    "\n"
    "_Author: Le Dinh Minh Quan (23127460) - NLP in Industry, Final Assignment (custom P21)._\n"
    "\n"
    "> **NOT investment advice.** Observational, historical analysis only; correlation is not causation.\n"
    "> Financial PhraseBank is CC-BY-NC-SA-3.0 (non-commercial) - coursework use with citation."))

CELLS.append(md("## 0. Controls"))
CELLS.append(code(
    "#@title Controls { run: 'auto' }\n"
    "USE_DRIVE = True           #@param {type:'boolean'}\n"
    "CLONE_FROM_GIT = True      #@param {type:'boolean'}\n"
    "GIT_URL = 'https://github.com/ledinhminhquan/21_Financial_News_Sentiment.git'  #@param {type:'string'}\n"
    "TRAIN_CLASSIFIER = True    #@param {type:'boolean'}\n"
    "USE_REAL_DATA = True       #@param {type:'boolean'}   # Financial PhraseBank (NC) vs synthetic\n"
    "EPOCHS = 5                 #@param {type:'integer'}\n"
    "RUN_AUTOPILOT = True       #@param {type:'boolean'}\n"
    "print('controls set')"))

CELLS.append(md("## 1. GPU check"))
CELLS.append(code(
    "!nvidia-smi -L || echo 'No GPU - runtime > Change runtime type > GPU (H100/A100/L4/T4)'\n"
    "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),\n"
    "                    '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"))

CELLS.append(md("## 2. Drive mount + paths"))
CELLS.append(code(
    "import os\n"
    "if USE_DRIVE:\n"
    "    from google.colab import drive; drive.mount('/content/drive')\n"
    "    BASE = '/content/drive/MyDrive/finsent'\n"
    "else:\n"
    "    BASE = '/content/finsent'\n"
    "os.makedirs(BASE, exist_ok=True)\n"
    "os.environ['FINSENT_ARTIFACTS_DIR'] = BASE + '/artifacts'\n"
    "os.environ['HF_HOME'] = BASE + '/hf'\n"
    "print('artifacts ->', os.environ['FINSENT_ARTIFACTS_DIR'])"))

CELLS.append(md("## 3. Get the code"))
CELLS.append(code(
    "import os\n"
    "if CLONE_FROM_GIT:\n"
    "    if not os.path.isdir('/content/repo'):\n"
    "        !git clone $GIT_URL /content/repo\n"
    "    else:\n"
    "        !cd /content/repo && git pull --ff-only || true\n"
    "    PROJ = '/content/repo'\n"
    "else:\n"
    "    PROJ = BASE + '/21_Financial_News_Sentiment'\n"
    "os.environ['PROJ'] = PROJ\n"
    "assert os.path.isdir(PROJ + '/src/finsent'), 'repo not found at ' + PROJ\n"
    "print('repo at', PROJ)"))

CELLS.append(md("## 4. Install (Colab-safe)\n"
                "Install the ML/serving/report deps from `requirements_colab.txt` (torch is "
                "preinstalled on Colab), then the package with `--no-deps`."))
CELLS.append(code(
    "!pip -q install -r $PROJ/requirements_colab.txt\n"
    "!pip -q install -e $PROJ --no-deps\n"
    "import importlib, finsent; importlib.reload(finsent)\n"
    "print('finsent', finsent.__version__)"))

CELLS.append(md("## 5. GPU auto-profile -> write `train_colab.yaml`"))
CELLS.append(code(
    "import torch, yaml, os\n"
    "name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'\n"
    "if 'H100' in name: bs, bf16, tf32 = 64, True, True\n"
    "elif 'A100' in name: bs, bf16, tf32 = 48, True, True\n"
    "elif 'L4' in name:  bs, bf16, tf32 = 32, True, True\n"
    "elif 'T4' in name:  bs, bf16, tf32 = 16, False, False\n"
    "else:               bs, bf16, tf32 = 8, False, False\n"
    "cfg = {'data': {'use_hf': bool(USE_REAL_DATA), 'sentiment_dataset': 'takala/financial_phrasebank',\n"
    "                'sentiment_config': 'sentences_allagree', 'n_news': 1500, 'n_days': 240, 'seed': 42},\n"
    "       'model': {'base_model': 'ProsusAI/finbert', 'num_train_epochs': int(EPOCHS),\n"
    "                 'per_device_train_batch_size': bs, 'class_weighted': True, 'bf16': bf16, 'tf32': tf32},\n"
    "       'market': {'price_source': 'synthetic', 'index_symbol': '^GSPC'},\n"
    "       'agent': {'llm_fallback_enabled': False}}\n"
    "os.makedirs(PROJ + '/configs', exist_ok=True)\n"
    "open(PROJ + '/configs/train_colab.yaml','w').write(yaml.safe_dump(cfg, sort_keys=False))\n"
    "print(f'GPU={name} -> batch_size={bs} bf16={bf16}')\n"
    "print(open(PROJ + '/configs/train_colab.yaml').read())"))

CELLS.append(md("## 6. Sanity-check (classifier + corpus + synthetic)"))
CELLS.append(code("!cd $PROJ && finsent --config configs/train_colab.yaml data"))

CELLS.append(md("## 7. ONE-BUTTON AUTOPILOT\n"
                "data -> baseline -> **train FinBERT** -> evaluate -> tune -> error-analysis -> quality "
                "-> benchmark -> demo -> monitoring -> **report.pdf + slides.pptx** -> grade -> bundle. "
                "Each step is isolated; training is skipped automatically if no GPU."))
CELLS.append(code(
    "flag = '' if TRAIN_CLASSIFIER else '--no-train'\n"
    "if RUN_AUTOPILOT:\n"
    "    !cd $PROJ && finsent --config configs/train_colab.yaml autopilot $flag\n"
    "else:\n"
    "    print('RUN_AUTOPILOT is off - use the individual steps below.')"))

CELLS.append(md("## 8. Individual steps (optional)"))
CELLS.append(code(
    "# Train only:\n"
    "# !cd $PROJ && finsent --config configs/train_colab.yaml train-classifier\n"
    "# Evaluate (full, with the fine-tuned FinBERT):\n"
    "# !cd $PROJ && finsent --config configs/train_colab.yaml evaluate\n"
    "# Abstention-threshold sweep:\n"
    "# !cd $PROJ && finsent --config configs/train_colab.yaml tune\n"
    "# Report + slides only:\n"
    "# !cd $PROJ && finsent --config configs/train_colab.yaml generate-report\n"
    "# !cd $PROJ && finsent --config configs/train_colab.yaml generate-slides"))

CELLS.append(md("## 9. Diagnostics"))
CELLS.append(code(
    "!cd $PROJ && finsent --config configs/train_colab.yaml grade\n"
    "!cd $PROJ && finsent --config configs/train_colab.yaml demo-agent"))

CELLS.append(md("## 10. Test the trained classifier"))
CELLS.append(code(
    "from finsent.config import load_config\n"
    "from finsent.models.sentiment import load_sentiment_model\n"
    "cfg = load_config(PROJ + '/configs/train_colab.yaml')\n"
    "clf = load_sentiment_model(cfg, prefer='transformer')\n"
    "for t in ['Shares surge as quarterly profit beats estimates',\n"
    "          'The bank plunges on a fraud probe and mounting losses',\n"
    "          'The company reports revenue in line with expectations']:\n"
    "    lab, conf, probs = clf.predict([t])[0]\n"
    "    print(f'{lab:9s} ({conf:.2f})  {t}')"))

CELLS.append(md("## 11. Locate deliverables"))
CELLS.append(code(
    "import glob, os\n"
    "root = os.environ['FINSENT_ARTIFACTS_DIR']\n"
    "for pat in ['submission/*/report.pdf','submission/*/slides.pptx','submission/*/submission_bundle.zip',\n"
    "            'runs/*/eval.json','models/*']:\n"
    "    for p in glob.glob(os.path.join(root, pat)):\n"
    "        print(p)\n"
    "print('\\nDownload report.pdf + slides.pptx + submission_bundle.zip from your Drive.')"))


def main():
    nb = {"cells": CELLS,
          "metadata": {"accelerator": "GPU",
                       "colab": {"provenance": [], "toc_visible": True},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Wrote", NB)


if __name__ == "__main__":
    main()
