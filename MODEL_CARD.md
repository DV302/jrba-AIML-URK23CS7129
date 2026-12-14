# Model Card – Malligai Fibernet Churn Prediction

**Author:** V. Devesh (`URK23CS7129`)  
**Model Recommended:** `logistic_balanced` (`LogisticRegression(max_iter=1000, class_weight="balanced")`)

## 1. What the model does

This model predicts which Malligai Fibernet (MFN) broadband subscribers are likely to churn in the next month (`churned = 1`). Its purpose is to help Ms. Revathi's retention team prioritize proactive retention phone calls with loyalty offers before customers disconnect. Given MFN's business economics—a retention call costs about ₹50 whereas a churned customer represents roughly ₹8,388/year in lost revenue (₹699 × 12)—the pipeline prioritizes catching actual churners (high recall) over raw accuracy.

## 2. Data

The dataset (`data/customers.csv`) contains **621 raw rows** from MFN's billing system across 3 urban areas (Madurai City, Thiruparankundram, Avaniyapuram) and 4 rural blocks (Melur, Usilampatti, Peraiyur, Vadipatti). After applying the 8 cleaning rules in `prep.py` (removing 5 rows with missing `churned`, 12 duplicate `customer_id` rows, and 4 rows with invalid `tenure_months`), **600 clean rows** remain, with **158 churners (26.3%)** and **31 missing `avg_speed_mbps` values**.

The data is split 75/25 stratified (`random_state=42`) into **450 training rows** and **150 test rows** (40 churners). Eight leak-free features are used:
- **Numeric (6):** `tenure_months`, `monthly_fee`, `avg_speed_mbps`, `outages_last_3m`, `support_calls_last_3m`, `late_payments_last_6m` (imputed with training medians and standardized using training statistics only).
- **Categorical (2):** `plan`, `payment_mode` (one-hot encoded on training categories only).

`customer_id`, `area`, `area_type`, and `final_bill_raised` are excluded from training features.

## 3. Results

All metrics below were measured on the held-out 150-row test set:

| Model | Accuracy | Precision | Recall | F1 | Confusion `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `baseline` (`DummyClassifier`) | 0.733 | 0.000 | 0.000 | 0.000 | `[[110, 0], [40, 0]]` |
| `logistic` | 0.800 | 0.750 | 0.375 | 0.500 | `[[105, 5], [25, 15]]` |
| `logistic_balanced` | 0.680 | 0.429 | 0.600 | 0.500 | `[[78, 32], [16, 24]]` |
| `tree` (`max_depth=4`) | 0.747 | 0.571 | 0.200 | 0.296 | `[[104, 6], [32, 8]]` |
| `leakage` (`logistic` + `final_bill_raised`) | 0.993 | 1.000 | 0.975 | 0.987 | `[[110, 0], [1, 39]]` |

- **5-fold CV F1 (`logistic_balanced`, training rows only):** `0.527 ± 0.055`.
- Although `logistic` has higher accuracy (0.800) and the same F1 (0.500), it finds only **15 of 40** churners (`recall = 0.375`). `logistic_balanced` catches **24 of 40** churners (`recall = 0.600`), saving 9 more subscribers at a small extra call cost (₹50 per false positive vs. ₹8,388 annual revenue lost per missed churner).
- The `leakage` experiment achieves 0.993 accuracy only because `final_bill_raised` is recorded after a customer initiates disconnection; it would fail in real deployment where future churners do not yet have a final bill raised.

## 4. Fairness check

Evaluating `logistic_balanced` on the test set grouped by `area_type`:

| `area_type` | Customers | Actual Churn % | Predicted Churn % | Recall |
| :--- | :---: | :---: | :---: | :---: |
| Rural | 68 | 26.5% | 36.8% | 0.500 |
| Urban | 82 | 26.8% | 37.8% | 0.682 |

Even though `area_type` and `area` are excluded from features, rural and urban subscribers churn at almost identical rates (26.5% vs. 26.8%), yet the model detects only **50.0%** of rural churners compared to **68.2%** of urban churners. This disparity can occur through proxy correlations in features such as `payment_mode` (higher cash usage in rural blocks), `plan`, `avg_speed_mbps`, or `outages_last_3m`. MFN should audit rural false negatives, collect better service-quality signals (such as outage duration and support ticket text), and review whether threshold tuning or separate outreach quotas are needed so rural subscribers receive equal retention attention.

## 5. Limitations and safe use

- **Small sample size:** Trained on 450 rows from a single regional snapshot; performance may drift as plans or network infrastructure change.
- **Incomplete router telemetry:** 31 customers lack `avg_speed_mbps`, reducing signal for accounts with silent or offline routers.
- **No direct complaint context:** Behavioral billing counts do not capture recent WhatsApp complaint severity.
- **What the model must NOT be used for:** This model must **never** be used to disconnect customers, increase tariffs, deny support, refuse new installations, or discriminate against customers by area or payment method. Predictions must only guide supportive, voluntary retention outreach reviewed by MFN staff.
