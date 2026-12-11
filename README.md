# Fuzzy Steering Model – Set #1

**Student:** Wong Ming Hui (A202101)
**Course:** KKMM4843 Artificial Intelligence in Manufacturing – Fuzzy Model Individual Assignment

This assignment is a Mamdani fuzzy inference system that decides the steering angle of an autonomous vehicle when an obstacle is ahead.

| | Variable | Range |
|---|---|---|
| Input 1 | Distance to obstacle | 0 – 50 m |
| Input 2 | Vehicle speed | 0 – 120 km/h |
| Output | Steering angle | 0 – 40° (0° = straight, + = right, − = left) |

**Method:** AND = min, implication = min (clip), aggregation = max, centroid defuzzification. There are 12 rules (4 distance terms × 3 speed terms).

---

## Option A – Online simulator (no installation needed)

Open this link in any browser:

### 👉 https://minghui2003.github.io/Fuzzy_Steering_A202101/

Backup link: https://fuzzylogic-a202101.vercel.app/

How to use it:
1. **Set the inputs** with the *Distance* and *Speed* sliders, or click one of the ready-made scenarios.
2. **Read the result**: the steering angle updates immediately, and the road animation shows the car turning.
3. **Scroll down to see the 3 FIS steps**: fuzzification (membership values), rule firing strengths, and the aggregated output with its centroid.
4. The **control surface** and the **parameters** used are shown at the bottom of the page.

The simulator uses the same membership functions and rules as the Python program, so both give the same steering angle for the same inputs.

> An offline copy of the simulator is in this folder as `dashboard.html`. Double-click it to open it in a browser.

---

## Option B – Run the Python program in VS Code

### 1. One-time setup
1. Install **Python 3** from https://www.python.org/downloads/ (tick *"Add Python to PATH"* during installation).
2. Install **VS Code** and, inside VS Code, the **Python** extension by Microsoft (Extensions panel, `Ctrl + Shift + X`, search "Python").
3. In VS Code, open this assignment folder with **File → Open Folder…**
4. Open the terminal with **Terminal → New Terminal** (or `` Ctrl + ` ``) and install the two libraries:
   ```
   pip install numpy matplotlib
   ```

### 2. Run the worked example
Open `fuzzy_steering.py` and click the **▶ Run Python File** button at the top-right of the editor, or type in the terminal:
```
python fuzzy_steering.py
```
This runs the worked example (**distance = 18 m, speed = 66 km/h**) and:
- prints every step in the terminal: fuzzification, the 12 rules with their firing strengths, the hand-calculation centroid table and the final steering angle;
- saves 4 figures in the `figures/` folder (this takes a few seconds);
- records the run in `results/run_log.csv` and `results/run_log.json`.

### 3. Try your own values
```
python fuzzy_steering.py --distance 10 --speed 40
```

Other options:

| Command | What it does |
|---|---|
| `python fuzzy_steering.py --distance 10 --speed 40 --no-plots` | Prints the result only, without making figures (faster) |
| `python fuzzy_steering.py --distance 10 --speed 40 --note "test 1"` | Saves a note with the run in the log |
| `python fuzzy_steering.py --batch` | Runs the 7 standard test cases and prints a summary table |
| `python fuzzy_steering.py --help` | Lists all options |

---

## Files in this folder

| File / folder | Contents |
|---|---|
| `report/Fuzzy_Report_A202101_Steering.pdf` | The written report (5 pages) |
| `fuzzy_steering.py` | The full fuzzy system: membership functions, rule base, inference, centroid, plots and run log |
| `dashboard.html`, `index.html` | The simulator page (`index.html` is what GitHub Pages serves) |
| `figures/` | The 4 figures used in the report (300 dpi PNG), re-created on every run |
| `results/` | `run_log.csv` and `run_log.json`, one row for each run |

Figures produced:
1. `fig1_membership_functions.png`: membership functions of distance, speed and steering
2. `fig2_aggregation_centroid.png`: clipped output sets, the aggregated shape and the centroid
3. `fig3_control_surface_3d.png`: 3D control surface, steering = f(distance, speed)
4. `fig4_heatmap_response_curves.png`: top view of the surface and response curves at fixed speeds

---

## Troubleshooting
- **`python` is not recognised**: reinstall Python with *"Add Python to PATH"* ticked, or use `py fuzzy_steering.py` instead.
- **`ModuleNotFoundError: No module named 'numpy'`**: run `pip install numpy matplotlib` again.
- **Inputs outside the range** (for example a distance of 60 m) are clipped to the nearest limit (50 m).
