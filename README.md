# Quantitative Fraud Risk Modeling : P&L Optimization

## 1. Executive Summary: The Mindset
Let's be real. In high-stakes financial environments, standard ML metrics like Accuracy or F1-Score don't pay the bills. This project isn't about running another basic academic tutorial; it's about treating fraud detection as a pure **Quantitative Financial Risk** problem. 

The goal? Optimize the **P&L (Profit and Loss)** under strict algorithmic constraints, balancing the brutal cost of systemic fraud against the business friction of blocking legitimate customers.

## 2. Engineering Architecture
No bloated scripts here. The pipeline is built for production constraints:
* **Memory Optimization:** Cloud RAM is expensive. I implemented deep downcasting (64-bit to 32/8-bit), slicing the dataset's memory footprint by 50% before it even touches the model.
* **Data Integrity:** Handled silent data corruption and missing values natively. If it breaks the pipeline, it breaks in production.
* **Latency Constraints:** Heavy gradient boosting models are too slow for live banking. I deployed a constrained tree-based ensemble (Random Forest) to guarantee blazing-fast inference times.

## 3. The Money: Custom Financial Loss Function
A model is only as good as the euros it saves. I built a custom loss function to evaluate the algorithm based on actual monetary bleed instead of abstract statistics:
* **False Negatives (The Breach):** The bank eats the total transaction amount.
* **False Positives (The Friction):** The bank absorbs a fixed €15 administrative cost per blocked legitimate customer.
* **Formula:** `Total Financial Bleed = Sum(FN * Transaction Amount) + Sum(FP * €15)`

## 4. Performance & ROI (The Bottom Line)
Evaluated on a strictly stratified, highly imbalanced test set of 56,962 transactions. Here are the numbers:

| Metric | Scenario | Financial Impact |
| :--- | :--- | :--- |
| **Baseline Loss** | Do-Nothing Scenario (0% blocked) | € 18,396,500.00 |
| **Model Loss** | Random Forest (FN + FP bleed) | € 6,233,035.00 |
| **Net ROI** | Capital Saved | **€ 12,163,465.00** |

*The Trade-off:* We initially tested a Penalized Logistic Regression that showed a €17.1M ROI. The catch? A Precision score of 0.06. It was carpet-bombing the customer base and destroying the user experience. We scrapped it. The Random Forest acts like a scalpel (Precision 0.79), securing over €12M while preserving customer trust.

## 5. Opening the Black Box (Systemic Risk)
A black-box model is useless for the Chief Risk Officer (CRO). To comply with GRC standards, we extracted the systemic risk drivers to provide actionable intelligence to the security engineering teams. The top fraud vectors to patch immediately are:
1. **V14** (20.9% decision weight)
2. **V10** (12.5% decision weight)
3. **V4** (12.3% decision weight)
