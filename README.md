<div align="center">

# ⚽ Football Match Prediction
**Dynamic Funnel Elo · Dixon–Coles Double Poisson**

*Chan Huan Yee (`103615`) · Seng Zhi Jie (`106256`) · Dr. Cynthia Kon · S1 2026/27*

</div>

---

## 🔄 How It Works

```mermaid
flowchart LR
    A["📅 Match Totals<br/>G · SoT · Shots"] --> B["📈 Funnel Elo<br/>Att / Def (init 1500)"]
    B --> C["⚙️ Log-Linear xG<br/>λₕ, μₐ (MLE fit)"]
    C --> D["🎯 Dixon–Coles<br/>9×9 Grid · τ(x,y; ρ)"]
    D --> E["🏆 1X2 Odds<br/>P(H) · P(D) · P(A)"]
    A -.->|"Post-match update (zero leakage)"| B
```

> **Zero leakage:** every prediction uses only matches `1 … m − 1`. Validation fixtures sharing a date are predicted *before* updating.

---

## 📊 Out-of-Sample Results *(160 unseen 2026/27 EPL matches)*

| Metric ↓ | Baseline | Our Model | Gain | Visual Gap |
| :--- | :---: | :---: | :---: | :--- |
| **Log-Loss** | `1.0794` | **`1.0351`** | **`−4.10%`** | `██████████░░░░` |
| **Brier Score** | `0.6532` | **`0.6235`** | **`−4.55%`** | `█████████░░░░░` |
| **RPS** | `0.2226` | **`0.2091`** | **`−6.09%`** | `████████░░░░░░` |

*Baseline = 2025/26 league frequencies (`42.63% H` · `27.37% D` · `30.00% A`).*

<!-- Optional: upload PNGs to assets/ to display inline -->
<!-- [assets/eval_metrics_comparison.png] -->

---

## 🏟️ Match Demo: Arsenal vs Liverpool

| Home Win (`x > y`) | Draw (`x = y`) | Away Win (`x < y`) | Expected Goals |
| :---: | :---: | :---: | :---: |
| **`52.82%`** | **`27.45%`** | **`19.74%`** | `λₕ = 1.62` · `μₐ = 0.91` |

`1X2 Bar:`  `🟩🟩🟩🟩🟩 52.8% H`  `🟧🟧🟧 27.5% D`  `⬛⬛ 19.7% A`

**Top 4 Scorelines:** `1–1` (**13.05%**) · `1–0` (11.66%) · `2–0` (10.49%) · `2–1` (9.51%)

<!-- [assets/score_grid_ars_liv.png] -->

---

## ⚙️ Fitted MLE Parameters *(380 training matches)*

| `c₀` (Intercept) | `c₁` (Elo Slope) | `γ` (Home Boost) | `ρ` (Low-Score τ) | NLL Drop |
| :---: | :---: | :---: | :---: | :---: |
| **`0.3940`** | **`2.1099`** | **`0.2117`** *(+23.58%)* | **`−0.1112`** | `1115.40 → 1105.35` |

<details>
<summary><b>📐 Equations & Verification Checks (click to expand)</b></summary>

- **Funnel Score:** $P = 0.50\,G + 0.35\,(0.30\,\text{SoT}) + 0.15\,(0.11\,\text{Shots})$
- **Expected / Actual Share:** $E = \frac{1}{1 + 10^{(R_{\text{def}} - R_{\text{att}} - 60\,I_{\text{home}})/400}}, \quad S = \frac{P}{P + 1.35}$
- **Zero-Sum Update ($K=20$):** $\Delta = K(S-E), \quad R'_{\text{att}} = R_{\text{att}}+\Delta, \quad R'_{\text{def}} = R_{\text{def}}-\Delta$
- **xG Link:** $\lambda_h = \exp(c_0 + c_1\frac{E_{h,\text{att}}-E_{a,\text{def}}}{400}+\gamma), \quad \mu_a = \exp(c_0 + c_1\frac{E_{a,\text{att}}-E_{h,\text{def}}}{400})$
- **Verification ✅:**
  - `ρ = 0` matches independent Poisson to **8 decimals**
  - 3-start Nelder–Mead converges to **`NLL = 1105.3545`**
  - `G_max = 8` retains **`99.971%`** probability mass
  - `K ∈ {10, 20, 30}` preserves club ranking order

</details>

---

## 📁 Repo Map

```text
Football-prediction/
├── E0.csv                 # 380 matches (2025/26 EPL training)
├── validation_set.csv     # 160 matches (2026/27 EPL validation)
├── football_model.ipynb   # Full 25-cell executed notebook
├── football_model.py      # Standalone Python pipeline
└── README.md
```

## 🚀 Quick Start

```bash
pip install numpy pandas scipy matplotlib jupyter
jupyter notebook football_model.ipynb   # or: python football_model.py
```

---

## ⚠️ Limits → Next Upgrades

| Limit | Upgrade | Effort |
| :--- | :--- | :---: |
| Fixed global `γ`, `H` | Club-specific home advantage `γᵢ` | 🟡 Low–Mod |
| Cold start at `1500` | Championship prior for promoted clubs | 🟡 Low–Mod |
| Fixed Poisson dispersion | Conway–Maxwell–Poisson (CMP) | 🟠 Mod–High |
| Team-only / no red cards | Player ratings · in-match state model | 🔴 High |

<details>
<summary><b>📚 Key References</b></summary>

Dixon & Coles (1997) · Hubáček et al. (2022) · Benz & Lopez (2023) · Yeung et al. (2023) · Holmes & McHale (2024) · Jung & Jung (2025) · Florez et al. (2025) · Michels et al. (2025) · Maia et al. (2026) · Sallis et al. (2026)

</details>