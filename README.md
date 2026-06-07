# Quantitative Fraud Risk Modeling: P&L Optimization

## 1. Overview
This project frames transaction fraud detection as a quantitative risk optimization problem. Rather than relying solely on standard machine learning metrics (Accuracy, F1-Score), the objective is to minimize the overall Profit and Loss (P&L) impact by balancing the direct financial loss of undetected fraud against the operational friction of blocking legitimate transactions.

## 2. Engineering Architecture
The data pipeline is designed to meet strict production constraints:
* **Memory Optimization:** Implemented data downcasting (64-bit to 32/8-bit), reducing the dataset's memory footprint by 50% prior to model ingestion.
* **Data Integrity:** Native handling of missing values and silent data corruption to prevent pipeline failures in live environments.
* **Latency:** Deployed a constrained tree-based ensemble (Random Forest) to guarantee low-inference times required for real-time transaction processing.

## 3. Financial Loss Function
Model performance is evaluated using a custom loss function tied directly to monetary impact:
* **False Negatives (FN):** The institution absorbs the full transaction amount.
* **False Positives (FP):** The institution absorbs a fixed €15 administrative and friction cost per legitimate transaction blocked.
* **Optimization Target:** `Total Loss = Σ(FN × Transaction Amount) + Σ(FP × €15)`

## 4. Performance & ROI
The model was evaluated on a strictly stratified, highly imbalanced test set of 56,962 transactions. 

| Metric | Scenario | Financial Impact |
| :--- | :--- | :--- |
| **Baseline Loss** | No intervention (0% blocked) | € 18,396,500.00 |
| **Model Loss** | Random Forest (FN + FP cost) | € 6,233,035.00 |
| **Net ROI** | Capital Saved | **€ 12,163,465.00** |

*Model Selection Note:* A Penalized Logistic Regression yielded a higher theoretical ROI (€17.1M) but was discarded due to an unacceptably low precision score (0.06), which would have caused severe operational bottlenecks. The Random Forest model was selected as it maintains a high precision (0.79) while still delivering over €12M in cost reduction.

## 5. Systemic Risk Drivers
To meet GRC (Governance, Risk, and Compliance) standards and provide actionable intelligence to security teams, the primary fraud vectors identified by feature importance are:
1. **V14** (20.9% decision weight)
2. **V10** (12.5% decision weight)
3. **V4** (12.3% decision weight)
