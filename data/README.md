# Data

The project uses the public Kaggle dataset **Epileptic Seizure Recognition**
(original source: Bonn University EEG database, Andrzejak et al., 2001).

- Kaggle page: https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
- File expected here: `Epileptic Seizure Recognition.csv`

## Columns

| Column | Meaning |
|---|---|
| `Unnamed` | original segment identifier (e.g. `X21.V1.791`) |
| `X1` ... `X178` | 178 consecutive EEG samples (about 1.03 s at 173.61 Hz; cut from a 23.6 s recording) |
| `y` | label 1-5 (1 = seizure activity, 2 = tumour region, 3 = healthy area, 4 = eyes closed, 5 = eyes open) |

## Download

Option A (Kaggle CLI, needs a Kaggle API token in `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d harunshimanto/epileptic-seizure-recognition -p data/ --unzip
```

Option B (direct HTTP download, no login):

```powershell
Invoke-WebRequest -Uri "https://www.kaggle.com/api/v1/datasets/download/harunshimanto/epileptic-seizure-recognition" -OutFile data/epileptic-seizure-recognition.zip
Expand-Archive -Path data/epileptic-seizure-recognition.zip -DestinationPath data -Force
```