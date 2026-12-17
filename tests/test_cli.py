from semantic_cache.cli import main


def test_demo_runs_and_reports_hits(capsys):
    main()
    out = capsys.readouterr().out
    assert "[HIT ]" in out
    assert "[MISS]" in out
    assert "LLM calls made:" in out
    assert "demo pricing" in out
