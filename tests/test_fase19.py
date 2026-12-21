"""Fase 19: analisis review round 2 di scripts/fase19.py (subset emas tiga model, kebocoran teks, audit berbobot, manifes)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "notebooks"))

import fase19 as f19  # noqa: E402

KA, GA, NA_ = "ꦏ", "ꦒ", "ꦤ"


def test_plain_is_the_same_normalisation_as_the_gold_subset():
    import nb_gold as ng

    for text in ("ꦏ ꦒ​ꦤ", " ꦏꦺꦴ‌‍ ", "ꦏ\tꦒ\n", ""):
        assert f19.plain(text) == ng.plain(text)


def test_page_issue_and_number_come_from_the_crop_name():
    assert f19.page_of("fresh/images/1927-02-10_p07_c0_l007.png") == "1927-02-10_p07"
    assert f19.issue_of("1927-02-10_p07") == "1927-02-10" and f19.page_number("1927-02-10_p07") == 7
    assert f19.name_of("images/a_p1_c0_l0.png") == "a_p1_c0_l0.png" == f19.name_of("a_p1_c0_l0.png")


def test_scored_ignores_spaces_on_both_sides_and_counts_edits_against_the_label():
    rows = f19.scored({"i_p1_c0_l0.png": KA + " " + GA, "i_p2_c0_l0.png": KA * 4}, {"i_p1_c0_l0.png": KA + GA + " ", "i_p2_c0_l0.png": KA * 3 + GA + GA})
    assert [r["edits"] for r in rows] == [0, 2] and [len(r["ref"]) for r in rows] == [2, 4]
    assert [r["page"] for r in rows] == ["i_p1", "i_p2"] and rows[0]["issue"] == "i"


def test_overlap_counts_ngrams_inside_lines_and_identical_lines():
    source = [KA * 5 + GA * 5]
    o = f19.overlap([KA * 5 + GA * 5, KA * 6, NA_ * 4, KA * 2], source, n=4)
    assert o["identical_lines"] == 1 and o["lines"] == 4
    assert o["ngrams"] == 7 + 3 + 1 + 0            # baris lebih pendek dari n tidak punya n-gram
    assert o["ngrams_found"] == 7 + 3              # ꦏꦏꦏꦏ ada di sumber; ꦤꦤꦤꦤ tidak
    assert f19.overlap([], source)["share"] == 0.0
    assert f19.line_share(KA * 6, {KA * 4}, n=4) == 1.0 and f19.line_share(KA, {KA * 4}, n=4) == 0.0


def test_adjacent_pages_share_the_issue_and_differ_by_one_page():
    fresh = {"a_p05", "a_p07", "b_p06", "a_p20"}
    assert f19.adjacent(fresh, {"a_p06"}) == {"a_p05", "a_p07"}
    assert f19.adjacent(fresh, {"c_p06"}) == set() and f19.adjacent(fresh, {"a_p20"}) == set()


def test_weighted_share_scales_every_page_to_its_kept_lines():
    pages = [{"kept": 100, "judged": 5, "differ": 1}, {"kept": 10, "judged": 5, "differ": 0}]
    assert f19.weighted_share(pages, "differ") == pytest.approx(20 / 110)
    equal = [{"kept": 10, "judged": 5, "differ": 1}, {"kept": 10, "judged": 5, "differ": 0}]
    assert f19.weighted_share(equal, "differ") == pytest.approx(0.1)   # bobot sama = porsi sampel
    lo, hi = f19.weighted_ci(pages, "differ", resamples=400)
    assert 0.0 <= lo <= 20 / 110 <= hi <= 0.2


def test_check_stops_when_a_released_figure_is_not_reproduced():
    f19.check("x", 0.09494, 0.0949)
    with pytest.raises(SystemExit, match="tidak mereproduksi"):
        f19.check("x", 0.0960, 0.0949)


def gold_fixture():
    rows, reads = [], {m: {} for m in [f19.OFFICIAL] + [f"{a}_s{s}" for a in ("ft", "ftctrl") for s in f19.SEEDS]}
    for i in range(12):
        image = f"i{i % 3}_p{i % 4:02d}_c0_l{i:03d}.png"
        status = "kept" if i % 3 else "no_match"
        text = KA * 20
        rows.append({"image_path": f"fresh/images/{image}", "filter_status": status, "crop_kind": "line",
                     "label_source": "reader" if i == 0 else "aligner label confirmed by the reader", "gold_text": "" if i == 11 else text})
        for m in reads:
            wrong = 1 if m.startswith("ft_") else (4 if status == "kept" else 8)
            reads[m][image] = GA * wrong + KA * (20 - wrong) + " "
    rows.append({"image_path": "fresh/images/i0_p00_c0_l099.png", "filter_status": "non_javanese", "crop_kind": "not Javanese script",
                 "label_source": "", "gold_text": ""})
    for m in reads:
        reads[m]["i0_p00_c0_l099.png"] = ""
    return rows, reads


def test_gold_analysis_scores_all_models_on_the_same_labels_and_reports_coverage():
    rows, reads = gold_fixture()
    out = f19.analyze_gold(rows, reads, resamples=300, verify=False)
    assert out["crops"] == 13 and out["text_lines"] == 12 and out["gold_lines"] == 11
    assert out["text_lines_without_label"] == {"all": 1, "kept": 1, "rejected": 0}
    assert out["cer"]["kept"]["lines"] == 7 and out["cer"]["rejected"]["lines"] == 4
    assert out["cer"]["kept"][f19.OFFICIAL] == pytest.approx(0.2) and out["cer"]["rejected"][f19.OFFICIAL] == pytest.approx(0.4)
    assert out["cer"]["all"]["ft"] == pytest.approx([0.05] * 3)
    e = out["effects"]["ft - ftctrl (all)"]
    assert e["established"] and e["mean_diff"] == pytest.approx(0.05 - (7 * 4 + 4 * 8) / 220)
    assert e["lines"] == 11 and e["ci95_hier"][1] < 0 and e["ci95_issues"][1] < 0 and e["p_perm"] < 0.05
    assert out["effects"]["ft - ftctrl (rejected)"]["mean_diff"] == pytest.approx(0.05 - 0.4)
    same = out["effects"]["ftctrl - fase9_ctrl (all)"]
    assert same["mean_diff"] == 0 and not same["established"] and "ci95_hier" not in same


def test_evidence_table_keeps_criterion_holm_and_hierarchical_interval_in_separate_cells():
    table = f19.evidence_table()
    rows = {line.split(" & ")[0]: [c.strip(" \\") for c in line.split(" & ")] for line in table.strip().splitlines()}
    assert list(rows) == list(f19.ARM_NAMES.values()) and all(len(r) == 11 for r in rows.values())
    spacing, logical, fonts = rows["No syllable spacing"], rows["Logical order"], rows["No extra fonts"]
    assert spacing[6:10] == ["$+0.21$", "yes", "0.021", "0.070"] and spacing[10].startswith("[$-0.02$")
    assert logical[1:5] == ["$-0.37$", "no", "0.416", "0.416"] and logical[6:10] == ["$+0.26$", "yes", "0.021", "0.053"]
    assert fonts[2:5] == ["yes", "$<0.001$", "0.001"] and fonts[5] == "[$+10.28$, $+15.68$]"
    assert rows["None of the factors"][5] == "[$+62.27$, $+84.31$]"      # lengan fase 15 ikut punya selang hierarkis


# ---- Berkas rilis: angka yang dikutip paper ---------------------------------------------------------------------------------


def test_release_files_reproduce_the_fresh_set_and_gold_subset_figures():
    gold = f19.analyze_gold(resamples=200)               # berhenti sendiri bila 9,49 / 7,98 / 13,54 tidak tereproduksi
    assert gold["gold_lines"] == 122 and gold["text_lines"] == 127 and gold["text_lines_without_label"] == {"all": 5, "kept": 0, "rejected": 5}
    assert gold["cer"]["kept"]["lines"] == 88 and gold["cer"]["rejected"]["lines"] == 34
    assert gold["label_source"] == {"aligner label confirmed by the reader": 107, "reader": 15}
    assert all(d < 0 for d in gold["effects"]["ft - ftctrl (all)"]["diff_per_seed"])


def test_fresh_crops_reconcile_and_no_fresh_page_is_a_development_page():
    rows = f19.manifest_rows("fresh")
    roles = {}
    for r in rows:
        roles[r["role"]] = roles.get(r["role"], 0) + 1
    assert roles == {"test line (primary metric)": 1758, "sensitivity only (aligner CER filter)": 13, "page-level scoring only": 868}
    assert sum(roles.values()) == 2639 and len({r["image"] for r in rows}) == 2639
    assert all((r["filter_status"] == "aligner_cer") == (r["role"].startswith("sensitivity")) for r in rows)
    dev = f19.manifest_rows("dev")
    assert sum(r["role"] == "fine-tuning line" for r in dev) == 1199 and sum(r["role"].startswith("validation") for r in dev) == 660
    assert not {r["page"] for r in rows} & {r["page"] for r in dev}
    groups = {r["issue"]: r["issue_group"] for r in dev}
    assert sorted(groups.values()).count("A") == 15 and len(groups) == 22
    assert all((r["role"] == "fine-tuning line") == (r["issue_group"] == "A") for r in dev if r["filter_status"] == "kept")
    assert sum(r["gold_sample"] == "yes" for r in rows) == 132 and sum(r["gold_label"] == "yes" for r in rows) == 122
    assert sum(bool(r["audit_verdict"]) for r in rows) == 210 and sum(bool(r["audit_verdict"]) for r in dev) == 88


def test_summary_on_disk_matches_the_release_files():
    path = f19.OUT / "summary_fase19.json"
    if not path.exists():
        pytest.skip("ringkasan belum dibuat")
    saved = json.loads(path.read_text(encoding="utf-8"))
    audit = f19.analyze_audit(resamples=200)
    for name in ("fresh", "development", "both"):
        assert saved["audit"][name]["weighted_share"] == pytest.approx(audit[name]["weighted_share"])
        assert saved["audit"][name]["judged"] == audit[name]["judged"]
    assert audit["both"]["judged"] == 298 and audit["both"]["differ"] == 4 and audit["both"]["differ_or_undecided"] == 13
    assert saved["leak"]["fresh_in_ft_train"]["identical_lines"] == 0 and saved["leak"]["pages"]["fresh_also_in_dev"] == 0
    assert saved["manifest"]["fresh"]["without_label"] == 868
