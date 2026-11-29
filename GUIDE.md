# Running the Drone Anomaly Project locally

Just want to try it? Use the live demo, no install needed:
<https://aboutdrone.streamlit.app>

Trained models are already in the repo, so you can run everything below
without training. Datasets are only needed for the DUT sample videos (step 5)
or for retraining.

## 1. What you need

- **Python 3.12**: <https://www.python.org/downloads/>
- **Git**
- An NVIDIA GPU is optional. Everything runs on CPU, just slower.

## 2. Get the code

Fork the repo on GitHub, then:

```powershell
git clone https://github.com/<your-username>/AboutDrone.git
cd AboutDrone
```

## 3. Install

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
```

Install PyTorch (pick one):

```powershell
# NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# CPU only
pip install torch torchvision
```

Then the rest:

```powershell
pip install -r requirements.txt
```

macOS / Linux: use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

## 4. Run it

**Demo app**

```powershell
streamlit run app/streamlit_app.py
```

It opens in the browser at <http://localhost:8501>. In **Analyse a video**,
choose **Upload video** and pick any drone video (.mp4/.avi/.mov/.mkv). You get
the annotated video, a per-track verdict with the identified drone model, and
the flagged time windows.

**Command line (one video)**

```powershell
python -m src.pipeline --source my_video.mp4 --out outputs/my_video
```

Results are written to `outputs/my_video/`.

**Synthetic trajectories tab** (optional, no download needed)

```powershell
python -m src.trajectory.synth
```

## 5. DUT sample videos (optional, ~6-7 GB free space)

The **DUT sample video** option in the app needs the DUT Anti-UAV dataset:

```powershell
python -m src.data.download --what dut
```

## 6. Retraining (optional)

To retrain everything you need all the datasets (~22 GB) and preferably a GPU.
See **Running everything** in the [README](README.md).

## Common problems

| Problem | Fix |
|---|---|
| `py` not found | Install Python 3.12 and tick "Add to PATH", or use `python` |
| Scripts blocked when activating venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `No module named src` | Run commands from the project root (the `AboutDrone` folder) |
| Video does not play in the app | `pip install -r requirements.txt` again (installs `imageio-ffmpeg`), restart the app |
| "DUT tracking videos not downloaded" | Do step 5, or use **Upload video** |
| Very slow | You are on CPU; use shorter videos |
