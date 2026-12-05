# Environment-aware structural health monitoring with a Temporal Convolutional Network (KW51 bridge)

Small research prototype: predict the **natural frequency of a structure from environmental data only** with a causal TCN, then use the **prediction residual as an anomaly score** to detect structural change. Explainability with **SHAP** shows which environmental drivers matter and how.

Data: the open KW51 railway bridge monitoring campaign (KU Leuven), 15 months of hourly tracked modal parameters (14 modes, frequencies and damping) and 11 environmental channels, including a retrofit that changed the structure mid-campaign.

![Residual-based detection](figures/fig3_tcn_residuals.png)

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Inspect the raw `.mat` file | `inspect_data.py` | variable list |
| 2. Build a clean table, plot all modes | `load_data.py` | `data/kw51.csv`, `fig1_frequencies.png` |
| 3. Temperature sensitivity and linear baseline | `explore_mode.py` | `fig2_f6_vs_temperature.png` |
| 4. Causal TCN (48 h of environment → f6) and residual detection | `train_tcn.py` | `tcn_f6.pt`, `fig3_tcn_residuals.png` |
| 5. SHAP attribution per channel and per lag | `shap_analysis.py` | `fig4_shap.png` |

Shared data loading and model code live in `common.py`.

## Method

- **Target:** frequency of mode 6 (about 2.92 Hz, 3.5 % missing), chosen for low missingness and a clear response both to frost and to the retrofit.
- **Inputs:** 10 environmental channels (bridge and air temperature, relative humidity, vapour pressure, global/diffuse/direct radiation, rain, wind speed), standardized on the training period.
- **Model:** causal TCN with 4 residual blocks (kernel 3, dilations 1, 2, 4, 8, 32 channels, dropout 0.1), receptive field 61 h, trained with MSE and early stopping.
- **Split:** train before 2019-04-15, validation 2019-04-15 → 2019-05-15, test after the retrofit (after 2019-09-27).
- **Detection rule:** residual outside ±3σ, with σ estimated on train and validation residuals.
- **Baseline:** linear regression on the same 10 channels (current hour).

## Results

| Model | Train RMSE | Validation RMSE | Mean residual after retrofit |
|---|---|---|---|
| Linear | 0.0065 Hz | 0.0064 Hz | +0.0609 Hz |
| **TCN** | **0.0044 Hz** | **0.0043 Hz** | **+0.0614 Hz** |

- The TCN reduces the error by about 33 % with no gap between train and validation.
- During the January 2019 frost, the linear residual reaches +0.04 Hz (false alarms), while the TCN residual stays within the band.
- After the retrofit, the residual settles at about +0.06 Hz, about 4.7 times the 3σ threshold (0.013 Hz). The residual also follows the stages of the works: a dip below −3σ in June 2019, an intermediate level around +0.03 Hz, then the final level.
- Raw temperature sensitivity above 0 °C: about −0.032 %/°C, so seasonal swings alone move f6 by about 1 %, half the size of the structural change.

![SHAP](figures/fig4_shap.png)

**What SHAP shows**

- **Frost non-linearity:** above about 3 °C the bridge-temperature contribution is small and nearly linear. Below 0 °C it rises to +0.01–0.025 Hz. The TCN learned the stiffening effect of frozen conditions without being told about it.
- **Bridge temperature dominates.** Air temperature gets little credit because the two are strongly correlated and the model relies on the more direct measurement.
- **Humidity and vapour pressure rank 2nd and 3rd.** Vapour pressure is a function of temperature and humidity, so these channels may act as an indirect temperature signal. SHAP alone cannot separate a physical humidity effect from this confounding. An ablation (retraining without them) is the next test.
- **Short memory:** attribution is concentrated on the current hour, with a weak spread over 1–10 h and faint daily-cycle bands. Thermal inertia is small for this steel bridge and would likely be larger for massive masonry.

## Limitations and next steps

- **Missing data:** bridge temperature has 12 % missing values, filled by linear interpolation, including across long gaps. Gaussian-process imputation with uncertainty would be more appropriate.
- **Short validation period** (one spring month, no frost).
- **One mode only.** Next: multi-output model for several modes and for damping ratios, with mode shapes as additional outputs.
- **Detection rule:** a fixed 3σ threshold. Next: statistical change-point or structural-break testing on the residuals or on the TCN features.
- Feature ablation to resolve the temperature/humidity confounding.

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

mkdir data && cd data
curl -L -o trackedmodes.zip "https://zenodo.org/records/3745914/files/trackedmodes.zip?download=1"
tar -xf trackedmodes.zip && cd ..

python load_data.py
python explore_mode.py
python train_tcn.py
python shap_analysis.py
```

The data is not redistributed in this repository (CC BY-NC-SA 4.0). It is downloaded from Zenodo.

## References

- K. Maes and G. Lombaert. Monitoring railway bridge KW51 before, during, and after retrofitting. *Journal of Bridge Engineering* (ASCE). Data: [Zenodo 3745914](https://zenodo.org/records/3745914).
- F. Dente, A. Combey, A. Lhéritier, R. Acuna-Agost, E. D. Mercerat. Preserving the World Heritage: Post-earthquake Monitoring Based on Structural Break Testing with Deep Temporal Convolutional Features. ECML PKDD.
- S. Bai, J. Z. Kolter, V. Koltun. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv:1803.01271, 2018.
- S. M. Lundberg and S.-I. Lee. A Unified Approach to Interpreting Model Predictions. NeurIPS 2017.

Author: Baderddine Guesmi
