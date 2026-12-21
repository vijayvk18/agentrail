from evals.runner import amain


async def test_eval_suite_passes_with_fake_provider(tmp_path):
    assert await amain(["--provider", "fake", "--out", str(tmp_path)]) == 0
    report = (tmp_path / "latest.md").read_text()
    assert "12/12 passed" in report
