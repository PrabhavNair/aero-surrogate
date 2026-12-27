# Aero Surrogate

Neural network predicting airfoil lift/drag from NACA shape (R² 0.997 / 0.922 on unseen airfoils), plus an LLM agent that calls it as a tool.

An XFoil run takes about 70 ms and sometimes fails to converge (the 4,400-run dataset takes about 5 minutes to build). The trained network answers in 0.14 ms, about 500× faster.

## How it works

### 1. Dataset ([`neural-wind-tunnel/build_dataset.py`](neural-wind-tunnel/build_dataset.py))

- Samples **400 random NACA 4-digit airfoils**: max camber 0 to 6%, camber position 20 to 60% of chord, thickness 6 to 18%.
- Runs XFoil on each at **11 angles of attack** (−6° to 14°, 2° steps), at Re = 200,000.
- **4,400 runs, 3,984 converged** (90.5%). Non-converged points are dropped.
- Output: [`dataset_train.csv`](neural-wind-tunnel/dataset_train.csv) with m, p, t, alpha, CL, CD, CM.

### 2. Model ([`neural-wind-tunnel/model.py`](neural-wind-tunnel/model.py))

An MLP: 4 inputs (m, p, t, alpha) → 64 → 64 → 2 outputs (CL, CD), ReLU activations. Inputs and outputs are normalized to mean 0, std 1.

### 3. Training ([`neural-wind-tunnel/train.py`](neural-wind-tunnel/train.py))

Adam (lr 1e-3), batch size 32, 200 epochs, MSE loss, 15% validation split (by row; see Results).

![Training loss](neural-wind-tunnel/training_loss.png)

### 4. Agent ([`agent.py`](agent.py), [`tools.py`](tools.py))

An LLM agent (Groq) with tools that include querying the surrogate model and searching a small airfoil knowledge base (ChromaDB, built from the `.dat` files in [`data/`](data/)). [`tunnel_serial.py`](tunnel_serial.py) talks to the [benchtop wind tunnel](https://github.com/PrabhavNair/benchtop-wind-tunnel)'s ESP32 over USB.

The agent's calculator runs in a restricted Python sandbox: a fixed list of NumPy functions, no imports, no file access except reading the airfoil files, and a 5 s limit.

## Results

Evaluated on **60 airfoil shapes the model never saw** (606 points), with [`evaluate.py`](neural-wind-tunnel/evaluate.py). Whole shapes are held out, and normalization stats come from the 340 training shapes only.

| Output | MAE    | R²    |
| ------ | ------ | ----- |
| CL     | 0.0188 | 0.997 |
| CD     | 0.0015 | 0.922 |

![Predicted vs XFoil on unseen airfoils](neural-wind-tunnel/pred_vs_xfoil.png)

CL is learned almost perfectly. CD is harder: its values are small and change sharply near stall, so it's where the model is weakest.

Why a separate evaluation: `train.py`'s validation split is by row, so the same airfoil shows up in training and validation at different angles. That makes the validation loss look better than it should. `evaluate.py` fixes that by holding out entire shapes.

### Baselines

Same 60 unseen airfoils, from [`baselines.py`](neural-wind-tunnel/baselines.py). Anything tuned (early stopping, XGBoost depth and tree count, k for nearest neighbors) was tuned on a validation split of the training shapes, never on the test set.

| Model                          | CL MAE     | CL R²     | CD MAE      | CD R²     |
| ------------------------------ | ---------- | --------- | ----------- | --------- |
| MLP (current, 200 epochs)      | 0.0188     | 0.997     | 0.00153     | 0.922     |
| MLP + early stopping           | 0.0178     | 0.997     | 0.00131     | 0.930     |
| **5-seed MLP ensemble**        | **0.0136** | **0.998** | **0.00108** | **0.931** |
| XGBoost (tuned)                | 0.0168     | 0.997     | 0.00140     | 0.914     |
| Nearest-neighbor interpolation | 0.0399     | 0.991     | 0.00245     | 0.792     |

- A single MLP is slightly worse than a tuned XGBoost; trees are strong on four tabular inputs.
- Early stopping helps most on drag (CD MAE down 14%). Validation loss bottomed out around epoch 136.
- Averaging five early-stopped networks gives the best result: **19% lower CL MAE and 23% lower CD MAE than XGBoost**, and about 28% lower than the current single model on both.
- XGBoost's search topped out at 3,000 trees, but going from 800 to 3,000 trees barely moved its error, so a larger search is unlikely to close the gap.

`predict.py` and the agent still use the single saved model; the ensemble is evaluation-only for now.

### vs. NeuralFoil

[NeuralFoil](https://github.com/peterdsharpe/NeuralFoil) is a published airfoil network from MIT (part of AeroSandbox), trained on far more XFoil data. [`neuralfoil_compare.py`](neural-wind-tunnel/neuralfoil_compare.py) runs it on the same 60 test airfoils at the same settings (Re 200k, n_crit 9), with no retraining.

| Model                   | CL MAE | CL R² | CD MAE  | CD R² |
| ----------------------- | ------ | ----- | ------- | ----- |
| NeuralFoil (xlarge)     | 0.0070 | 0.999 | 0.00075 | 0.952 |
| NeuralFoil (large)      | 0.0080 | 0.999 | 0.00072 | 0.953 |
| 5-seed MLP ensemble     | 0.0136 | 0.998 | 0.00108 | 0.931 |

NeuralFoil is about 2× more accurate on lift and 30% more accurate on drag. That's the expected gap for a model trained on 3,984 rows from one Reynolds number; more data (more shapes, more Reynolds numbers) is the clearest way to close it.

### Agent benchmark

[`benchmark.py`](benchmark.py) asks the agent 30 questions whose answers are computed from the same code its tools use: surrogate predictions, airfoil geometry from the `.dat` files, knowledge-base lookups, tunnel records, and general questions that need no tool. Each is scored on whether the agent picked a suitable tool and whether the final answer contains the right value. Model: `openai/gpt-oss-20b` on Groq.

| Category       | Questions | Tool choice | Correct answer |
| -------------- | --------- | ----------- | -------------- |
| Surrogate      | 11        | 11/11       | 11/11          |
| Geometry       | 11        | 11/11       | 10/11          |
| Knowledge base | 4         | 4/4         | 4/4            |
| Tunnel records | 2         | 2/2         | 1/1            |
| No tool needed | 2         | 2/2         | –              |
| **Overall**    | **30**    | **30/30**   | **26/27**      |

On the 21 numeric questions, the same model **without tools** got 5 right (24%), against 20 (95%) with them. Without tools it falls back on textbook values at the wrong Reynolds number (it guessed a NACA 2412's CD as 0.026 instead of 0.012) and misremembers geometry (Clark Y camber as 2% instead of 3.4%).

The one miss: the model generated malformed JSON for a `run_calculation` call and Groq rejected the request. Median latency is 13 s on Groq's free tier. Results: [`benchmark_agent.json`](benchmark_agent.json), [`benchmark_no-tools.json`](benchmark_no-tools.json).

## Run it

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# surrogate
cd neural-wind-tunnel
python train.py          # trains on dataset_train.csv (XFoil not needed)
python predict.py        # example predictions
python evaluate.py       # accuracy on held-out airfoils
python baselines.py      # vs early stopping, an ensemble, XGBoost, nearest neighbors (~10 min)
python neuralfoil_compare.py  # vs NeuralFoil on the same test airfoils
python build_dataset.py  # optional: regenerate the dataset (needs XFoil, ~5 min)
cd ..

# agent
copy .env.example .env   # then put your Groq API key in .env
python ingest.py         # builds the ChromaDB knowledge base
python chat.py           # start chatting with the agent
python benchmark.py      # 30-question agent benchmark (slow on the free tier)
```

## Limitations

- Only NACA 4-digit shapes, one Reynolds number (200,000), and angles from −6° to 14°. Anything outside that range is extrapolation.
- XFoil is itself an approximation; near stall its results are less reliable.
- The model predicts CL and CD only; CM is in the dataset but not used yet.
- The benchmark is small (30 questions) and every answer key comes from this repo's own data, so it measures tool use and faithful reporting, not general aerodynamics knowledge.

## Next steps

- Add Reynolds number as an input and generate data across the range the benchtop tunnel actually runs at.
- Compare predictions against measurements from the physical tunnel.
