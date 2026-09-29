import numpy as np
import pytest

from scripts.thesis import seq2seq_golden as G

GOLDEN = np.load(G.GOLDEN_PATH, allow_pickle=False) if G.GOLDEN_PATH.exists() else None


@pytest.mark.skipif(GOLDEN is None, reason="golden ausente: python -m scripts.thesis.seq2seq_golden --write")
@pytest.mark.parametrize("case", G.golden_cases())
def test_seq2seq_outputs_are_unchanged_for_every_protocol_case(case):
    current = G.run_case(case)
    keys = [k.split("::", 1)[1] for k in GOLDEN.files if k.startswith(f"{case}::")]
    assert set(keys) == set(current), f"{case}: conjunto de saidas mudou"
    for key in keys:
        expected = GOLDEN[f"{case}::{key}"]
        if expected.dtype.kind in "US":
            assert list(expected) == list(current[key]), f"{case}: estrutura de parametros mudou"
        else:
            np.testing.assert_allclose(current[key], expected, rtol=0, atol=1e-7, err_msg=f"{case}: {key}")
