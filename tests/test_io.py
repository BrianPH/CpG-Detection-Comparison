import numpy as np
import pytest

from cpg.io import encode, read_cpg_island_ext, read_epdnew_bed


def test_encode_mask_lowercase_excludes_repeats_and_n():
    codes = encode("ACGTacgtN", mask_lowercase=True)
    assert codes.tolist() == [0, 1, 2, 3, 4, 4, 4, 4, 4]


def test_encode_keep_lowercase_folds_repeats_to_uppercase_code():
    codes = encode("ACGTacgtN", mask_lowercase=False)
    assert codes.tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4]


def test_read_epdnew_bed_tss_plus_strand(tmp_path):
    # 60 bp feature: 49 upstream, 1 TSS, 10 downstream. chromStart=1000 ->
    # TSS = 1000 + 49 = 1049.
    bed = tmp_path / "epd.bed"
    bed.write_text("chr1\t1000\t1060\tNM_001_1\t900\t+\n")
    records = read_epdnew_bed(bed)
    assert records == [{"chrom": "chr1", "tss": 1049, "strand": "+", "name": "NM_001_1"}]


def test_read_epdnew_bed_tss_minus_strand(tmp_path):
    # Same 60 bp feature on the - strand: transcription runs toward
    # decreasing coordinates, so upstream is the high-coordinate side.
    # TSS = chromStart + 10 = 1010 (== chromEnd - 50 = 1060 - 50).
    bed = tmp_path / "epd.bed"
    bed.write_text("chr1\t1000\t1060\tNM_002_1\t900\t-\n")
    records = read_epdnew_bed(bed)
    assert records == [{"chrom": "chr1", "tss": 1010, "strand": "-", "name": "NM_002_1"}]


def test_read_cpg_island_ext_with_bin_column(tmp_path):
    f = tmp_path / "cpg.txt"
    f.write_text("585\tchr1\t28735\t29810\tCpG:_111\t1075\t111\t731\t20.7\t68\t0.85\n")
    result = read_cpg_island_ext(f)
    assert result["chr1"] == [(28735, 29810)]
    assert result["chr2"] == []


def test_read_cpg_island_ext_without_bin_column(tmp_path):
    # A Table Browser export without the leading `bin` column (10 fields).
    f = tmp_path / "cpg.txt"
    f.write_text("chr1\t28735\t29810\tCpG:_111\t1075\t111\t731\t20.7\t68\t0.85\n")
    result = read_cpg_island_ext(f)
    assert result["chr1"] == [(28735, 29810)]


def test_read_cpg_island_ext_rejects_unrecognised_layout(tmp_path):
    f = tmp_path / "cpg.txt"
    f.write_text("chr1\t28735\t29810\n")  # only 3 fields, neither 10 nor 11
    with pytest.raises(ValueError):
        read_cpg_island_ext(f)
