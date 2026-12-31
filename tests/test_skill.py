"""End-to-end verification suite for the open-standard `google-cloud-agent-search` Agent Skill.

Validates:
  1. `agentskills.io` SKILL.md structure, YAML frontmatter, length budget, and link integrity.
  2. Security & portability of bundled scripts (100% Python stdlib, zero network or secret access).
  3. Real CLI execution (pass & fail cases, exit codes, JSON output) of all 4 bundled validators:
     - scripts/audit_schema.py
     - scripts/validate_formula.py
     - scripts/check_import_plan.py
     - scripts/check_wire_payload.py
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO_ROOT / "skills" / "google-cloud-agent-search"
SKILL_MD = SKILL_DIR / "SKILL.md"
SCRIPTS_DIR = SKILL_DIR / "scripts"

_ALLOWED_STDLIB = sys.stdlib_module_names | {"__future__"}
_FORBIDDEN_MODULES = frozenset(
    {"urllib", "http", "socket", "ssl", "ftplib", "smtplib", "subprocess", "httpx", "requests"}
)


def _parse_frontmatter(md_text: str) -> dict[str, str]:
    match = re.match(r"^---\n(.*?)\n---\n", md_text, flags=re.S)
    assert match is not None, "SKILL.md is missing YAML frontmatter delimited by ---"
    raw = match.group(1)
    fields: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []
    for line in raw.splitlines():
        if re.match(r"^[a-zA-Z0-9_-]+:", line):
            if current_key is not None:
                fields[current_key] = " ".join(x.strip() for x in buf).strip()
            k, v = line.split(":", 1)
            current_key = k.strip()
            v_clean = v.strip()
            buf = [] if v_clean in {">-", ">", "|", "|-"} else [v_clean]
        elif current_key is not None:
            buf.append(line)
    if current_key is not None:
        fields[current_key] = " ".join(x.strip() for x in buf).strip()
    return fields


def _run_cli(script_name: str, args: list[str], *, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name), *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )


def test_skill_frontmatter_structure_and_relative_links() -> None:
    text = SKILL_MD.read_text(encoding="utf-8")
    fm = _parse_frontmatter(text)
    assert fm["name"] == "google-cloud-agent-search"
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", fm["name"])
    assert fm["name"] == SKILL_DIR.name
    assert 40 <= len(fm["description"]) <= 1024
    assert "VAIS" not in fm["description"]
    assert fm.get("license") == "Apache-2.0"

    lines = text.splitlines()
    assert len(lines) <= 220, f"SKILL.md should stay concise (got {len(lines)} lines)"

    ref_links = sorted(set(re.findall(r"references/[a-zA-Z0-9_.-]+\.md", text)))
    script_links = sorted(set(re.findall(r"scripts/[a-zA-Z0-9_.-]+\.py", text)))
    assert len(ref_links) == 5, f"Expected 5 reference docs, found {ref_links}"
    assert len(script_links) == 4, f"Expected 4 validator scripts, found {script_links}"
    for rel in ref_links + script_links:
        p = SKILL_DIR / rel
        assert p.is_file() and p.stat().st_size > 200, f"Missing or empty skill file: {rel}"


def test_skill_scripts_are_standalone_stdlib_and_zero_network() -> None:
    script_files = sorted(SCRIPTS_DIR.glob("*.py"))
    assert len(script_files) == 4
    for sf in script_files:
        src = sf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(sf))
        assert "os.environ" not in src and ".env" not in src, f"{sf.name} must not read env/secrets"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in _FORBIDDEN_MODULES, f"{sf.name} imports forbidden module {top}"
                    if top != "google":
                        assert top in _ALLOWED_STDLIB, f"{sf.name} imports non-stdlib module {top}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in _FORBIDDEN_MODULES, f"{sf.name} imports forbidden module {top}"
                if top == "google":
                    assert sf.name == "check_wire_payload.py", "Only check_wire_payload.py may optionally import google.*"
                else:
                    assert top in _ALLOWED_STDLIB, f"{sf.name} imports non-stdlib module {top}"


def test_skill_cli_validators_end_to_end() -> None:
    minimal_schema_path = str(REPO_ROOT / "03-production-proxy-dual-cache" / "schema_retrievable_minimal.json")

    bad_schema = json.dumps(
        {
            "$schema": "https://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "title": {"type": "string", "keyPropertyMapping": "title", "indexable": False},
                "popularity_score": {"type": "number", "indexable": True, "retrievable": False},
                "vec_missing_dim": {"type": "array", "keyPropertyMapping": "embedding_vector", "items": {"type": "number"}},
                "bad_arr": {"type": "array", "dynamicFacetable": True, "items": {"type": "string"}},
                "null_obj": {"type": "object", "properties": None},
            },
        }
    )
    good_embedding_schema = json.dumps(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "title": {"type": "string", "keyPropertyMapping": "title"},
                "vec": {
                    "type": "array",
                    "keyPropertyMapping": "embedding_vector",
                    "dimension": 768,
                    "items": {"type": "number"},
                },
                **{f"p_{i}": {"type": "string", "prefixMatchable": True} for i in range(10)},
                **{f"m_{i}": {"type": "string", "partialMatchable": True} for i in range(10)},
                **{f"s_{i}": {"type": "string", "saytCompatible": True} for i in range(3)},
            },
        }
    )

    bq_bad_plan = json.dumps(
        {
            "operation": "import_bigquery",
            "table_size_bytes": 10_000,
            "data_schema": "document",
            "id_field": "doc_id",
        }
    )
    bq_empty_schema_ok = json.dumps(
        {
            "operation": "import_bigquery",
            "table_size_bytes": 10_000,
            "data_schema": "",
        }
    )
    bq_csv_bad = json.dumps(
        {
            "operation": "import_bigquery",
            "table_size_bytes": 10_000,
            "data_schema": "csv",
            "id_field": "doc_id",
        }
    )
    gcs_full_active_bad = json.dumps(
        {
            "operation": "import_gcs",
            "gcs_uris": ["gs://my-bucket/docs/*.jsonl"],
            "data_schema": "content-with-faq-csv",
            "matched_file_count": 5,
            "max_file_bytes": 1_000_000,
            "reconciliation_mode": "FULL",
            "active_full_lro": True,
        }
    )
    gcs_faq_ok = json.dumps(
        {
            "operation": "import_gcs",
            "gcs_uris": ["gs://my-bucket/faq/*.csv"],
            "data_schema": "content-with-faq-csv",
            "matched_file_count": 5,
            "max_file_bytes": 1_000_000,
            "auto_generate_ids": True,
        }
    )
    inline_bad = json.dumps(
        {
            "operation": "import_inline",
            "document_count": 10,
            "reconciliation_mode": "BOGUS",
            "auto_generate_ids": True,
        }
    )
    inline_ok = json.dumps(
        {
            "operation": "import_inline",
            "document_count": 25,
            "reconciliation_mode": "INCREMENTAL",
        }
    )
    update_bad_plan = json.dumps(
        {
            "operation": "update_document",
            "allow_missing": True,
            "update_mask": ["structData.title", "content", "parentDocumentId", "derivedStructData"],
        }
    )
    reset_good_plan = json.dumps(
        {
            "operation": "schema_reset",
            "new_schema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {"duration_seconds": {"type": "integer", "indexable": True}},
            },
            "reimport_gcs_uris": ["gs://my-bucket/catalog/*.jsonl"],
            "poll_purge_lro": True,
        }
    )

    search_good = json.dumps(
        {
            "query": "distributed systems",
            "pageSize": 20,
            "contentSearchSpec": {"summarySpec": None},
            "relevanceFilterSpec": {
                "keywordSearchThreshold": {"relevanceThreshold": "LOW"},
                "semanticSearchThreshold": {"semanticRelevanceThreshold": 0.25},
            },
            "dataStoreSpecs": [
                {"dataStore": "projects/123456789012/locations/global/collections/default_collection/dataStores/ds-en"}
            ],
            "searchAddonSpec": {"disableGenerativeAnswerAddOn": True},
            "rankingExpression": "1.0 * rr(-1.0 * default_rank, 2.0)",
            "rankingExpressionBackend": "RANK_BY_FORMULA",
        }
    )
    search_bad = json.dumps(
        {
            "query": "jazz",
            "session": "projects/p/locations/global/collections/default_collection/engines/e/sessions/-",
            "contentSearchSpec": {"summarySpec": {"summaryResultCount": 5}},
            "relevanceFilterSpec": {
                "keywordRelevanceThreshold": {"relevanceThreshold": "LOW"},
                "semanticSearchThreshold": 0.25,
            },
            "searchAddonSpec": {"disableSemanticAddOn": True},
            "orderBy": "publish_date desc",
            "rankingExpression": "1.0 * relevance_score",
            "embeddingSpec": {},
            "dataStoreSpecs": [
                {"dataStore": "projects/my-string-id/locations/global/collections/default_collection/dataStores/ds-1"},
                {"dataStore": "projects/123456789012/locations/global/collections/default_collection/dataStores/ds-2"},
                {"dataStore": "projects/123456789012/locations/global/collections/default_collection/dataStores/ds-2"},
            ],
        }
    )
    search_v1beta_p13n_warn = json.dumps(
        {
            "query": "jazz",
            "personalizationSpec": {"mode": "AUTO"},
            "rankingExpression": "",
        }
    )
    answer_bad = json.dumps(
        {
            "query": {"text": "how does it work"},
            "answerGenerationSpec": {"groundingSpec": {"filteringLevel": "LOW"}},
            "groundingSpec": {"filteringLevel": "HIGH"},
            "searchSpec": {"searchResultList": {"searchResults": [{"document": "projects/1/documents/d1"}]}},
            "queryUnderstandingSpec": {"queryRephraserSpec": {"maxRephraseSteps": 6}},
        }
    )
    answer_null_safe = json.dumps(
        {
            "query": {"text": "null guard"},
            "answerGenerationSpec": {"answerLanguageCode": "en"},
            "searchSpec": {"searchResultList": {"searchResults": None}},
            "queryUnderstandingSpec": {"queryRephraserSpec": {"maxRephraseSteps": None}},
        }
    )
    ds_v1_bad = json.dumps(
        {
            "displayName": "ES Store",
            "contentConfig": "NO_CONTENT",
            "languageInfo": {"languageCode": "es"},
            "documentProcessingConfig": {"chunkingConfig": {"layoutBasedChunkingConfig": {"chunkSize": 500}}},
        }
    )
    ds_v1beta_en_warn = json.dumps(
        {
            "displayName": "EN Store",
            "contentConfig": "NO_CONTENT",
            "languageInfo": {"languageCode": "en"},
        }
    )

    jobs: list[tuple[str, str, list[str], str | None]] = [
        ("schema_minimal_ok", "audit_schema.py", [minimal_schema_path, "--formula-fields", "c.popularity_score", "--json"], None),
        ("schema_embedding_ok", "audit_schema.py", ["-", "--json"], good_embedding_schema),
        ("schema_bad", "audit_schema.py", ["-", "--formula-fields", "c.popularity_score", "c.123", "--json"], bad_schema),
        ("formula_ok", "validate_formula.py", ["-1.0 * log(default_rank) + 0.5 * bm25Score + 0.2 * media_title_match", "--json"], None),
        ("formula_spaceless_ok", "validate_formula.py", ["-1.0*default_rank", "--json"], None),
        ("formula_flag_spaceless_ok", "validate_formula.py", ["-e", "-1.0*default_rank", "--pool-size", "25", "--json"], None),
        ("formula_short_eq_ok", "validate_formula.py", ["-e=-1.0*default_rank", "--json"], None),
        ("formula_warn", "validate_formula.py", ["1.0 * rr(-1.0 * default_rank, 60.0) + 0.1 * is_nan(c.pop)", "--pool-size", "10", "--json"], None),
        ("formula_bad_rank", "validate_formula.py", ["1.0 * topicality_rank", "--json"], None),
        ("formula_bad_neg_rr", "validate_formula.py", ["-1.0 * rr(-1.0 * default_rank, 2.0)", "--json"], None),
        ("formula_bad_log_neg", "validate_formula.py", ["1.0 * log(-1.0 * default_rank)", "--json"], None),
        ("formula_bad_paren_k", "validate_formula.py", ["rr(-1.0 * default_rank, (2.0))", "--json"], None),
        ("import_bq_bad", "check_import_plan.py", ["-", "--json"], bq_bad_plan),
        ("import_bq_empty_ok", "check_import_plan.py", ["-", "--json"], bq_empty_schema_ok),
        ("import_bq_csv_bad", "check_import_plan.py", ["-", "--json"], bq_csv_bad),
        ("import_gcs_full_bad", "check_import_plan.py", ["-", "--json"], gcs_full_active_bad),
        ("import_gcs_faq_ok", "check_import_plan.py", ["-", "--json"], gcs_faq_ok),
        ("import_inline_bad", "check_import_plan.py", ["-", "--json"], inline_bad),
        ("import_inline_ok", "check_import_plan.py", ["-", "--json"], inline_ok),
        ("update_bad", "check_import_plan.py", ["-", "--json"], update_bad_plan),
        ("reset_ok", "check_import_plan.py", ["-", "--json"], reset_good_plan),
        # --multi-datastore overridden to single-store when dataStoreSpecs has 1 item!
        ("wire_search_ok", "check_wire_payload.py", ["--endpoint", "search", "--multi-datastore", "-", "--json"], search_good),
        ("wire_strict_proto", "check_wire_payload.py", ["--endpoint", "search", "--strict-proto", "-", "--json"], search_good),
        ("wire_search_bad", "check_wire_payload.py", ["--endpoint", "search", "-", "--json"], search_bad),
        ("wire_v1beta_p13n_warn", "check_wire_payload.py", ["--endpoint", "search", "--api-version", "v1beta", "-", "--json"], search_v1beta_p13n_warn),
        ("wire_answer_bad", "check_wire_payload.py", ["--endpoint", "answer", "-", "--json"], answer_bad),
        ("wire_answer_null_ok", "check_wire_payload.py", ["--endpoint", "answer", "-", "--json"], answer_null_safe),
        ("wire_ds_v1_bad", "check_wire_payload.py", ["--endpoint", "create_datastore", "--api-version", "v1", "-", "--json"], ds_v1_bad),
        ("wire_ds_v1beta_en_warn", "check_wire_payload.py", ["--endpoint", "create_datastore", "--api-version", "v1beta", "-", "--json"], ds_v1beta_en_warn),
    ]

    results: dict[str, tuple[int, dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        future_map = {
            pool.submit(_run_cli, script, args, stdin_text=stdin_text): label
            for label, script, args, stdin_text in jobs
        }
        for fut in concurrent.futures.as_completed(future_map):
            label = future_map[fut]
            proc = fut.result()
            assert proc.stdout.strip(), f"{label} produced empty stdout (stderr={proc.stderr!r})"
            results[label] = (proc.returncode, json.loads(proc.stdout))

    assert results["schema_minimal_ok"][0] == 0 and results["schema_minimal_ok"][1]["ok"] is True
    assert results["schema_embedding_ok"][0] == 0 and results["schema_embedding_ok"][1]["prefix_matchable_count"] == 10
    assert results["schema_bad"][0] == 1 and len(results["schema_bad"][1]["errors"]) >= 6

    assert results["formula_ok"][0] == 0 and results["formula_ok"][1]["ok"] is True
    assert results["formula_spaceless_ok"][0] == 0 and results["formula_spaceless_ok"][1]["ok"] is True
    assert results["formula_flag_spaceless_ok"][0] == 0 and results["formula_flag_spaceless_ok"][1]["ok"] is True
    assert results["formula_short_eq_ok"][0] == 0 and results["formula_short_eq_ok"][1]["ok"] is True
    assert results["formula_warn"][0] == 0 and len(results["formula_warn"][1]["warnings"]) >= 2
    assert results["formula_bad_rank"][0] == 1
    assert results["formula_bad_neg_rr"][0] == 1
    assert results["formula_bad_log_neg"][0] == 1
    assert results["formula_bad_paren_k"][0] == 1

    assert results["import_bq_bad"][0] == 1
    assert results["import_bq_empty_ok"][0] == 0
    assert results["import_bq_csv_bad"][0] == 1 and len(results["import_bq_csv_bad"][1]["errors"]) == 2
    assert results["import_gcs_full_bad"][0] == 1
    assert results["import_gcs_faq_ok"][0] == 0
    assert results["import_inline_bad"][0] == 1 and len(results["import_inline_bad"][1]["errors"]) == 2
    assert results["import_inline_ok"][0] == 0
    assert results["update_bad"][0] == 1 and len(results["update_bad"][1]["errors"]) == 5
    assert results["reset_ok"][0] == 0 and results["reset_ok"][1]["ok"] is True

    assert results["wire_search_ok"][0] == 0 and results["wire_search_ok"][1]["ok"] is True
    strict_rc, strict_body = results["wire_strict_proto"]
    if strict_body.get("proto_checked"):
        assert strict_rc == 0 and strict_body["ok"] is True
    else:
        assert strict_rc == 1 and any("--strict-proto" in e for e in strict_body["errors"])
    assert results["wire_search_bad"][0] == 1 and len(results["wire_search_bad"][1]["errors"]) >= 8
    assert results["wire_v1beta_p13n_warn"][0] == 0 and len(results["wire_v1beta_p13n_warn"][1]["warnings"]) == 1
    assert results["wire_answer_bad"][0] == 1 and len(results["wire_answer_bad"][1]["errors"]) >= 4
    assert results["wire_answer_null_ok"][0] == 0
    assert results["wire_ds_v1_bad"][0] == 1 and len(results["wire_ds_v1_bad"][1]["errors"]) == 2
    assert results["wire_ds_v1beta_en_warn"][0] == 0 and len(results["wire_ds_v1beta_en_warn"][1]["warnings"]) == 1
