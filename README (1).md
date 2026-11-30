# USA vs. China — Blind Two-GPU AI Wargame (2026 Data)

Two PyTorch PPO reinforcement-learning commanders trained **100% blind** on separate Google Colab **Tesla T4 GPUs** using public 2026 conventional military data — then placed head-to-head in a real-time wargame with **zero nukes**.

## How It Works
- **Identical AI Architecture:** Both sides use the exact same PyTorch PPO neural network architecture so neither country has an unfair brain advantage.
- **100% Blind Training:** GPU #1 only sees `usa_military_data_2026.json`; GPU #2 only sees `china_military_data_2026.json`. Neither AI ever sees the other country's weapons during training.
- **Pure Data Combat (No Nukes):** Every engagement is calculated from public weapon ranges, magazine/VLS counts, air-defense interceptors, and structural hit thresholds.

## Repository Structure
- `data/` — Verified 2026 public conventional military datasets (`usa_military_data_2026.json`, `china_military_data_2026.json`)
- `colab_notebooks/` — Ready-to-run Google Colab T4 GPU notebooks for blind training and live head-to-head evaluation
- `v1_first_attempt/` — First 300-episode blind self-play engine (`wargame_engine.py`), trained checkpoints (`.pt`), and training logs (`.csv`)

## Run It Yourself on Free Google Colab (T4 GPU)
1. Open the USA training notebook from `colab_notebooks/` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Upload the engine `.py` file and `data/usa_military_data_2026.json`, then run all cells to train and download `usa_ppo_t4.pt`.
3. Open the China + Battle notebook on a second Colab **T4 GPU**, upload `data/china_military_data_2026.json` to train China's AI blind, then upload `usa_ppo_t4.pt` + `usa_military_data_2026.json` to run the live head-to-head matches and render the 1080p radar replay.

## Public Data Sources (2026)
- [Global Firepower 2026 — China vs. United States](https://www.globalfirepower.com/countries-comparison-detail.php?country1=china&country2=united-states-of-america)
- [CSIS Missile Threat & Naval Analysis](https://missilethreat.csis.org/)

*Disclaimer: Simplified open-source RL simulation for educational and entertainment purposes. Classified intelligence, satellites, alliances, and real-world logistics are not modeled.*
