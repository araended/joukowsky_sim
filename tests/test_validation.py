from joukowsky_sim.validation import run_validation


def test_all_baseline_validation_checks_pass():
    results = run_validation()
    assert results
    assert all(result["passed"] for result in results)

