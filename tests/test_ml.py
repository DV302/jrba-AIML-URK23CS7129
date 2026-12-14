import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----


def test_encode_labels_case_spaces_and_invalid():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_no_leakage():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    X_tr, X_te, y_tr, y_te, scaler = ml_utils.split_and_scale(X, y)
    assert len(X_tr) == 30
    assert len(X_te) == 10
    assert sum(y_te) == 3
    assert X_tr.mean(axis=0) == pytest.approx([0.0, 0.0], abs=1e-6)


def test_apply_threshold_custom_cutoff():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


def test_confusion_counts_fp_fn():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


def test_precision_recall_zero_denominator():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)
    assert ml_utils.precision_recall([0, 0, 0], [1, 1, 0]) == (0.0, 0.0)


def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


def _sample_customers_raw():
    columns = [
        "customer_id",
        "area",
        "area_type",
        "plan",
        "monthly_fee",
        "tenure_months",
        "avg_speed_mbps",
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m",
        "payment_mode",
        "final_bill_raised",
        "churned",
    ]
    rows = [
        ["MFN1001", "Melur", "rural ", " PLUS ", "Rs 699", "39", "95.2", "1", "0", "0", "UPI", "No", "no"],
        ["MFN1001", "Melur", "rural", "plus", "699", "39", "95.2", "1", "0", "0", "UPI", "No", "No"],
        ["MFN1002", "Madurai City", "urban", "basic", "Rs 1,099", "12", "", "2", "3", "1", "Cash", "Yes", "YES"],
        ["MFN1003", "Avaniyapuram", "Urban", "pro", "999", "0", "180", "0", "1", "0", "AutoPay", "No", "No"],
        ["MFN1004", "Vadipatti", "Rural", "Basic", "499", "-3", "35", "1", "2", "1", "Cash", "No", "Yes"],
        ["MFN1005", "Usilampatti", "Rural", "Plus", "699", "10", "80", "0", "0", "0", "UPI", "No", ""],
    ]
    return pd.DataFrame(rows, columns=columns)


def test_clean_customers_rules_and_immutability(tmp_path):
    raw = _sample_customers_raw()
    raw_copy = raw.copy(deep=True)
    csv_path = tmp_path / "raw.csv"
    raw.to_csv(csv_path, index=False)

    loaded = prep.load_raw(csv_path)
    clean = prep.clean_customers(loaded)

    pd.testing.assert_frame_equal(loaded, raw_copy)
    assert list(clean.columns) == list(raw.columns)
    assert list(clean.index) == [0, 1]
    assert clean.loc[0, "area_type"] == "Rural"
    assert clean.loc[0, "plan"] == "Plus"
    assert clean.loc[0, "monthly_fee"] == 699
    assert clean.loc[1, "monthly_fee"] == 1099
    assert clean.loc[1, "churned"] == 1
    assert pd.isna(clean.loc[1, "avg_speed_mbps"])
    assert pd.api.types.is_integer_dtype(clean["tenure_months"])
    assert pd.api.types.is_integer_dtype(clean["outages_last_3m"])


def test_churn_rate_by_sorting():
    df = pd.DataFrame({
        "payment_mode": ["UPI", "Cash", "AutoPay", "Cash"],
        "churned": [0, 1, 0, 0],
    })
    rates = prep.churn_rate_by(df, "payment_mode")
    assert list(rates.index) == ["AutoPay", "Cash", "UPI"]
    assert rates.loc["Cash"] == 50.0


def test_prep_main_outputs_with_tmp_path(tmp_path, monkeypatch, capsys):
    raw = _sample_customers_raw()
    csv_path = tmp_path / "customers.csv"
    raw.to_csv(csv_path, index=False)
    monkeypatch.chdir(tmp_path)

    code = prep.main([str(csv_path)])
    captured = capsys.readouterr()

    assert code == 0
    assert "Raw rows: 6" in captured.out
    assert "Clean rows: 2" in captured.out
    assert "Churn rate: 50.0%" in captured.out
    assert "Missing avg_speed_mbps: 1" in captured.out
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


def test_train_pipeline_handles_nan_and_excludes_leakage():
    for forbidden in ("customer_id", "area", "area_type", "final_bill_raised"):
        assert forbidden not in train.FEATURES

    df = pd.DataFrame({
        "tenure_months": [1, 2, 3, 4, 5, 6, 7, 8],
        "monthly_fee": [499, 699, 999, 499, 699, 999, 499, 699],
        "avg_speed_mbps": [35.0, float("nan"), 180.0, 40.0, float("nan"), 190.0, 38.0, 95.0],
        "outages_last_3m": [2, 1, 0, 3, 1, 0, 2, 0],
        "support_calls_last_3m": [4, 1, 0, 5, 2, 0, 3, 1],
        "late_payments_last_6m": [2, 0, 0, 3, 1, 0, 2, 0],
        "plan": ["Basic", "Plus", "Pro", "Basic", "Plus", "Pro", "Basic", "Plus"],
        "payment_mode": ["Cash", "UPI", "AutoPay", "Cash", "UPI", "AutoPay", "Cash", "UPI"],
        "churned": [1, 0, 0, 1, 0, 0, 1, 0],
    })
    X_train, X_test, y_train, y_test = train.split_data(df)
    pipe = train.build_pipeline(train.DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)
    res = train.evaluate(pipe, X_test, y_test)
    assert set(res.keys()) == {"accuracy", "precision", "recall", "f1", "confusion"}


def test_group_report_matches_specification():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert tuple(report.loc["A"]) == (2, 0.0, 50.0, 0.0)
    assert tuple(report.loc["B"]) == (3, 100.0, 66.7, 0.667)


def test_tickets_clean_text_and_model_spec():
    assert tickets.clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"
    pipe = tickets.build_text_model()
    assert pipe.named_steps["tfidf"].ngram_range == (1, 2)
    assert pipe.named_steps["nb"].alpha == 0.1


def test_tickets_train_top_words_and_needs_human():
    rows = []
    for _ in range(4):
        rows.append(("bill amount double payment", "billing"))
        rows.append(("new fiber connection installation", "installation"))
        rows.append(("no internet red light", "no_connection"))
        rows.append(("slow speed 5 mbps", "slow_speed"))
    df = pd.DataFrame(rows, columns=["text", "category"])

    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    assert len(X_test) == 4
    assert metrics["accuracy"] == 1.0
    assert len(tickets.top_words(model, "billing", n=3)) == 3

    cat, prob = tickets.predict_ticket(model, "இணையம் வேலை செய்யவில்லை")
    assert cat == "needs_human"
    assert isinstance(cat, str)
    assert prob < 0.5


def test_tickets_main_empty_args_usage(capsys):
    code = tickets.main([])
    captured = capsys.readouterr()
    assert code == 1
    assert 'Usage: python tickets.py "<ticket text>"' in captured.err
