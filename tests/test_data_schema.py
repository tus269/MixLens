import pytest

from mixlens.data.schema import CMI_BINS, LABELS, Record, cmi_bin


@pytest.mark.parametrize("x,b", [(0, "0"), (0.1, "0-10"), (10, "0-10"), (10.01, "10-20"),
                                 (20, "10-20"), (25, "20-30"), (30, "20-30"), (30.5, ">30")])
def test_cmi_bin(x, b):
    assert cmi_bin(x) == b


def test_bins_and_labels_constants():
    assert CMI_BINS == ("0", "0-10", "10-20", "20-30", ">30")
    assert LABELS == ("negative", "neutral", "positive")


def test_record_json_has_schema_fields_and_no_mix():
    r = Record("vsfc-train-0", "ok", "positive", "education", "uit-vsfc", "unknown", False, False, "dataset", "train")
    assert set(r.to_json()) == {"id", "text", "label", "domain", "source", "license", "redistributable",
                                "commercial_ok", "label_origin", "split"}
    assert r.to_json()["redistributable"] is False


def test_record_defaults_unlabelled():
    r = Record("v-1", "x", None, "social", "vietmix", "dua", False, False)
    assert r.label_origin is None and r.split is None
