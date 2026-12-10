# Chi-Chi setup guide

These are the steps to go from a fresh laptop to a trained emotion model, the experiment results
we need for the course, and the working app. Tick things off as you go.

The project is split into two self-contained folders inside `Chi-Chi`:
- `model_training/` — dataset prep, feature extraction, model training, ONNX export, and experiments
- `application/` — the live FastAPI server, web pet UI, optional Electron window, and exported ONNX model

Run training/experiment commands from `Chi-Chi/model_training`, and app commands from `Chi-Chi/application`. Commands are written for Windows (PowerShell) first, with the Linux version next to them when it's different.

Rough times on a laptop without a GPU: installs take about 30 min, downloads 1 to 2 h (depends on
your internet), feature extraction 30 to 60 min, training 5 min, and each ASR experiment 10 to 30 min.
A GPU makes feature extraction a lot faster but you don't need one.

---

## Part 0: hardware

- [ ] 64-bit Windows 10/11 or Linux laptop with 4+ CPU cores. 16 GB RAM is best (8 GB works if you use Whisper `base`)
- [ ] 20 GB free disk space (datasets ~5 GB, models ~1 GB, Python packages ~4 GB)
- [ ] A microphone (a headset mic works best)

## Part 1: install the tools (only once)

| Tool | Version | What for | Where to get it |
|---|---|---|---|
| Python | 3.14.x (64-bit) | runs everything | python.org/downloads |
| Git | latest | version control, downloading CREMA-D | git-scm.com |
| Git LFS | latest | the CREMA-D audio is stored with Git LFS | git-lfs.com (already included in Git for Windows) |
| VS Code | latest | editor | code.visualstudio.com |
| Node.js | LTS (v26) | only for the floating desktop window (optional) | nodejs.org |

Don't use Python 3.15. onnxruntime doesn't have a 3.15 build yet, so `pip install` fails.

Windows:
- [ ] Install Python 3.14 and tick "Add python.exe to PATH" in the installer.
      Check with `py -3.14 --version`
- [ ] Install Git for Windows with the default options (Git LFS comes with it). Check with `git lfs version`
- [ ] (Optional) Install Node.js LTS. Check with `node -v`
- [ ] Go to Windows Settings → Privacy & security → Microphone and turn on both
      "Microphone access" and "Let desktop apps access your microphone".
- [ ] If PowerShell won't run the venv activate script, run this once:
      `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Linux (Ubuntu/Debian):
- [ ] Install the audio and LFS libraries:
      `sudo apt install git git-lfs libportaudio2 libsndfile1`
- [ ] Python 3.14: if `python3.14 --version` doesn't work, the easiest way is uv:
      `curl -LsSf https://astral.sh/uv/install.sh | sh` and then `uv python install 3.14`
- [ ] Your user has to be allowed to record: `arecord -l` should show your microphone.

## Part 2: make the Python environment

Each folder has its own `requirements.txt`. You can create one shared `.venv` at the `Chi-Chi` root or separate `.venv` folders inside `application/` and `model_training/`:

```powershell
# Shared environment (or run inside application\ / model_training\ separately)
cd Chi-Chi
python -m venv .venv                   # Linux: python3 -m venv .venv
.\.venv\Scripts\Activate.ps1           # Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r application\requirements.txt -r model_training\requirements.txt
```

- [ ] The environment is made and activated (your prompt starts with `(.venv)`)
- [ ] `pip install` finished with no errors
- [ ] Windows with an NVIDIA GPU only (optional): before the last line, install the CUDA build of PyTorch
      with the command from pytorch.org/get-started/locally, then install the requirements.
      On Linux the normal torch from pip already supports the GPU.
- [ ] Test app: `cd application; python -m pytest -q tests`
- [ ] Test training: `cd model_training; python -m pytest -q tests`
- [ ] Mic test: `python -c "import sounddevice as sd; print(sd.query_devices())"` lists your microphone

If Windows says `DLL load failed`, install the latest "Microsoft Visual C++ Redistributable (x64)"
from Microsoft and try again.

## Part 3: download the datasets (all free and open)

Run Parts 3 and 4 from the `model_training/` folder. All data goes in `model_training/data/raw/`. It's in `.gitignore`, so it never gets committed.

| Dataset | What we use it for | Licence | Size |
|---|---|---|---|
| CREMA-D | train/val/test for the emotion head | ODbL | ~0.6 GB of WAV audio |
| RAVDESS (speech) | second emotion test set | CC BY-NC-SA 4.0 | ~0.2 GB |
| LibriSpeech test-clean | ASR baseline (clean speech) | CC BY 4.0 | ~0.35 GB |
| AMI (headset, test) | ASR condition: real meeting speech | CC BY 4.0 | ~175 MB for 2 meetings, ~1.3 GB for all 16 |

3.1 CREMA-D (only the WAV audio, not the videos):
```powershell
mkdir data\raw -Force                     # Linux: mkdir -p data/raw
cd data\raw
$env:GIT_LFS_SKIP_SMUDGE=1                # Linux: export GIT_LFS_SKIP_SMUDGE=1
git clone https://github.com/CheyneyComputerScience/CREMA-D.git
cd CREMA-D
git lfs pull --include "AudioWAV/*"
cd ..\..\..                               # back to the Chi-Chi folder
python training\prepare_cremad.py --cremad-dir data\raw\CREMA-D
```
- [ ] `data/manifests/cremad.csv` exists. The script prints about 7,400 clips and the 70/15/15 split by actor.
      A few CREMA-D files are broken, so they get skipped and listed. That's normal.

3.2 RAVDESS:
```powershell
python training\prepare_ravdess.py --download
```
- [ ] `data/manifests/ravdess.csv` exists (calm and surprised get dropped on purpose)

3.3 LibriSpeech test-clean:
```powershell
python experiments\prepare_librispeech.py
```
- [ ] `data/manifests/librispeech_test_clean.csv` exists (2,620 utterances)

3.4 AMI meeting speech (optional, but good to have as a real-world condition):
```powershell
python experiments\prepare_ami.py --meetings 2
```
- [ ] `data/manifests/ami_ihm_test.csv` exists. With 2 meetings that's 1,253 utterances (about 1 hour).
      The warning about unauthenticated requests to the HF Hub is fine, you don't need an account.

3.5 Our own recordings (only needed if we present in Indonesian, see `docs/REPORT_DIFFERENCES.md`):
- [ ] Record 20+ short clips (WAV, any sample rate) of us reading a known text, one file per clip,
      each with a `.txt` file with the exact words, for example `data/own/indonesian/tobi_01.wav` + `tobi_01.txt`
- [ ] `python experiments\make_manifest.py --folder data\own\indonesian --name own_id`

## Part 4: train the emotion model

The first run downloads WavLM Base+ (~380 MB) from Hugging Face by itself. No account needed.

```powershell
python training\extract_features.py --dataset cremad  --kind wavlm     # this one is slow
python training\extract_features.py --dataset ravdess --kind wavlm
python training\extract_features.py --dataset cremad  --kind egemaps
python training\extract_features.py --dataset ravdess --kind egemaps
python training\train_baseline.py          # eGeMAPS + SVM / LightGBM baseline
python training\train_head.py              # WavLM Base+ head, 3 seeds
python training\export_onnx.py             # exports ..\application\models\emotion_int8.onnx and compares fp32 vs int8
```
- [ ] `model_training/data/features/` has four `.npz` files
- [ ] `model_training/results/emotion/` has JSON files and confusion matrix PNGs for the baseline and the WavLM head
- [ ] `application/models/emotion_int8.onnx` and `application/models/emotion_meta.json` exist
- [ ] `model_training/results/emotion/quantization.json` exists (size, speed and accuracy for fp32 vs int8)

## Part 5: run the app

Run from the `application/` folder:

```powershell
cd application
python -m backend.main
```
Open http://127.0.0.1:8000 in Chrome or Edge. The first time it starts it downloads Whisper `small` (~0.5 GB).

- [ ] The setup screen says "Emotion model: ready" and "Speech recognition: ready"
- [ ] Pick your microphone and a mode, press Start, talk for a minute, press Stop
- [ ] The summary screen shows words per minute, filler words and mood time
- [ ] Floating window (optional): in a second terminal run `cd application\desktop`, `npm install` (only the first time)
      and `npm start`. A small pet that stays on top shows up in the bottom right corner, above Zoom/Teams.

Settings go in `application/config.json` (copy `application/config.example.json` to start). For example `"asr_model": "base"`
on a slow laptop, `"asr_language": "id"` for Indonesian, and `"save_raw_audio": true` only if the
speaker agrees. Sessions are saved as JSON in `application/sessions/` and you can delete them in the app.

## Part 6: run the experiments (needed for the course)

Run these from the `model_training/` folder. Each command saves a JSON, a CSV and an error analysis markdown file in `model_training/results/`.
Use `--limit 300` to keep runs short. Use the same `--limit` and `--seed` for every condition so
they all use the same utterances.

| # | Experiment | Command | Report section |
|---|---|---|---|
| 1 | ASR baseline (clean speech) | `python experiments\eval_asr.py --manifest librispeech_test_clean --limit 300` | Technical Experiment: baseline WER/CER |
| 2 | Condition: white noise 10 dB | `... --condition noise --noise white --snr 10` | conditions |
| 3 | Condition: babble noise 5 dB | `... --condition noise --noise babble --snr 5` | conditions |
| 4 | Condition: fast speech | `... --condition speed --speed 1.25` | conditions |
| 5 | Condition: meeting speech | `python experiments\eval_asr.py --manifest ami_ihm_test --limit 300` | conditions |
| 6 | Condition: own mic / Indonesian | `python experiments\eval_asr.py --manifest own_id --language id` | conditions |
| 7 | Whisper size (tiny/base/small) | `... --model base --limit 100` and `--model tiny` | "Whisper size" decision (RTF vs WER) |
| 8 | Emotion: baseline vs WavLM head | already done in Part 4 | emotion metrics: accuracy, UAR, macro-F1, confusion matrix |
| 9 | Emotion: fp32 vs int8 | Part 4 `export_onnx.py` | quantization trade-off |
| 10 | Live latency | use the app for 3+ sessions, then `python experiments\analyze_sessions.py` | emotion delay < 1 s, transcript 1-2 s, RTF |

(`...` means `python experiments\eval_asr.py --manifest librispeech_test_clean --limit 300`)

- [ ] Run experiments 1 to 5 (the minimum is 1 baseline + 1 condition, more is better)
- [ ] Run 7 and fill in the "Whisper size" row in Technical Decisions
- [ ] Run 10 after a few real sessions on our own laptop
- [ ] `python experiments\summarize_results.py` puts every table for the report in `results/SUMMARY.md`
- [ ] Use `results/asr/*_errors.md` for the error analysis table (substitutions, deletions, insertions and examples)

Always copy the numbers for the report from `results/SUMMARY.md` instead of typing them from memory.
Anything we haven't measured yet stays as a `[placeholder]`.

## Part 7: user testing (at least 5 real users)

- [ ] Follow `docs/USER_TEST_KIT.md` (consent, tasks, questionnaire, results table)
- [ ] Connect the feedback to the WER results (for example, did users who noticed wrong words have a higher measured WER?)

## Part 8: report and AI log

- [ ] Fix the mismatches listed in `docs/REPORT_DIFFERENCES.md` (old A/V/D wording, language, frontend stack)
- [ ] Keep `docs/AI_USAGE_LOG.md` up to date (it's required and worth 10 %)
- [ ] Take screenshots: setup screen, the pet in each mood, summary screen, floating window over Zoom/Teams
- [ ] Push the code to GitHub (`data/`, `models/*.onnx`, `models/*.pt` and `sessions/` are left out on purpose)

## If something goes wrong

| Problem | Fix |
|---|---|
| `No module named backend` | run commands from the Chi-Chi folder with the venv activated |
| `PortAudio library not found` (Linux) | `sudo apt install libportaudio2` |
| It says "mic on" but nothing happens | wrong microphone picked, check the Windows mic privacy settings, or speak closer |
| The transcript is way behind | set `"asr_model": "base"` in `config.json` (the app also switches by itself when RTF > 1) |
| "No emotion model" warning | finish Part 4 first. Transcription still works without it |
| Hugging Face downloads are slow or blocked | try another network. Models are cached after the first download |
| The pet stays on "Listening" | it needs at least 1 s of detected speech in the last 3 s |
