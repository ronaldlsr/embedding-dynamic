"""Tests for src/data/anphy.py on small synthetic files."""

import numpy as np
import pytest

from src.data import anphy
from tests.test_edf_segments import RATE, write_edf


def write_staging(path, labels):
    path.write_bytes("".join(f"{lab}\t{30 * i}\t30\r\n" for i, lab in enumerate(labels)).encode())
    return path


def test_canonical_strips_case_and_ref_suffix():
    assert anphy.canonical("Fp1-Ref") == "FP1"
    assert anphy.canonical(" fz ") == "FZ"
    assert anphy.canonical("RLEG-") == "RLEG-"
    assert anphy.canonical("EDF Annotations") == "EDF ANNOTATIONS"


def test_staging_is_parsed_and_scored_span_found(tmp_path):
    labels, onsets = anphy.read_staging(write_staging(tmp_path / "s.txt", ["L", "L", "W", "N1", "N2", "R", "L"]))
    assert labels == ["L", "L", "W", "N1", "N2", "R", "L"]
    assert onsets.tolist() == [0, 30, 60, 90, 120, 150, 180]
    assert anphy.stage_codes(labels).tolist() == [-1, -1, 0, 1, 2, 4, -1]
    assert anphy.scored_span(labels) == (2, 6)


def test_staging_off_grid_or_unknown_label_is_refused(tmp_path):
    (tmp_path / "a.txt").write_text("W\t0\t30\nN1\t45\t30\n")
    with pytest.raises(anphy.AnphyError):
        anphy.read_staging(tmp_path / "a.txt")
    (tmp_path / "b.txt").write_text("W\t0\t30\nN4\t30\t30\n")
    with pytest.raises(anphy.AnphyError):
        anphy.read_staging(tmp_path / "b.txt")
    with pytest.raises(anphy.AnphyError):
        anphy.scored_span(["L", "L"])


def test_signal_and_derivation_on_a_contiguous_file(tmp_path):
    rec = anphy.open_recording(write_edf(tmp_path / "c.edf", onsets=[0, 1, 2, 3], reserved="EDF+C"))
    assert len(rec.segments) == 1 and rec.duration == 4.0 and rec.rate("eeg c3") == RATE
    c3 = rec.signal("EEG C3", 1.0, 3.0)
    expected = np.concatenate([100 * r + np.arange(RATE) for r in (1, 2)]) * 0.1
    assert np.allclose(c3, expected)
    assert np.allclose(rec.derive("EEG C3", "EEG C4", 1.0, 3.0), 2 * expected)       # C4 is stored as -C3
    assert np.allclose(rec.derive("EEG C3", ("EEG C3", "EEG C4"), 1.0, 3.0), expected)  # mean of both is 0
    assert np.allclose(rec.derive("EEG C3", None, 1.0, 3.0), expected)


def test_reading_across_a_gap_or_off_record_boundaries_is_refused(tmp_path):
    rec = anphy.open_recording(write_edf(tmp_path / "gap.edf", onsets=[0, 1, 2, 10, 11]))
    assert len(rec.segments) == 2
    assert len(rec.signal("EEG C3", 10.0, 12.0)) == 2 * RATE
    with pytest.raises(anphy.AnphyError):
        rec.signal("EEG C3", 2.0, 11.0)
    with pytest.raises(anphy.AnphyError):
        rec.signal("EEG C3", 0.5, 2.0)
    with pytest.raises(anphy.AnphyError):
        rec.signal("EEG Cz", 0.0, 1.0)


def test_artifact_matrix_is_matched_on_participant_number(tmp_path):
    h5py = pytest.importorskip("h5py")
    import io
    import zipfile

    def mat(n_epochs):
        buf = io.BytesIO()
        with h5py.File(buf, "w") as f:
            f["artndxn"] = np.ones((n_epochs, 83), np.uint8)
            f["visnum"] = np.full((n_epochs + 1, 1), -2.0, np.float32)
        return buf.getvalue()

    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Artifact matrix/EPCTl03_artndxn.mat", mat(5))
        f.writestr("Artifact matrix/EPCTL04_artndex.mat", mat(7))
    good, stage = anphy.read_artifact_matrix(z, "EPCTL03")
    assert good.shape == (5, 83) and good.dtype == bool and stage.tolist() == [-2] * 6
    assert anphy.read_artifact_matrix(z, "EPCTL04")[0].shape == (7, 83)
    with pytest.raises(anphy.AnphyError):
        anphy.read_artifact_matrix(z, "EPCTL05")
