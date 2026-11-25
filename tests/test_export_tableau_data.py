"""The Tableau export's parity check must fail loudly, with or without python -O."""

import pytest

from scripts.export_tableau_data import ParityError, check_parity


def test_matching_figures_pass():
    check_parity(2930, 586, 17764.88, 63822.74)


def test_every_mismatch_is_reported():
    with pytest.raises(ParityError) as caught:
        check_parity(2929, 585, 18000.0, 60000.0)
    message = str(caught.value)
    for expected in ("2930 rows, got 2929", "586 holdout rows, got 585", "17765, got 18000.00", "63823, got 60000.00"):
        assert expected in message
    assert "nothing was written" in message
