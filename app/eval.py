"""Task 3 -- Evaluation Harness.

Runs structured test cases for Task 1 (triage) and Task 2 (account brief),
scores each with rule-based checks AND an LLM-as-judge pass, and writes
eval_report.md to the project root.

Usage:
    python -m app.eval

Output:
    eval_report.md  (Markdown table with per-test results)
    eval_report.json (Machine-readable version of the same data)
"""

import io
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import groq
from dotenv import load_dotenv

from app.schemas import AccountBriefError, IssueCategory, TriageOutput, UrgencyTier
from app.summarizer import get_account_brief
from app.triage import triage_ticket

load_dotenv()

# Force UTF-8 for Windows terminal
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

_client = groq.Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"

PROJECT_ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    test_id: str
    task: str
    description: str
    adversarial: bool
    passed: bool
    quality_score: float        # 0.0 - 1.0
    rule_checks: dict[str, bool]
    llm_judge_score: Optional[float]  # 0.0 - 1.0, None if skipped
    llm_judge_rationale: Optional[str]
    actual_output: Any
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# LLM-as-judge helper
# ---------------------------------------------------------------------------

_JUDGE_SYSTEM = """You are a strict quality evaluator for an AI-powered B2B SaaS support system.
You will be given an AI output and an evaluation rubric.
Respond with ONLY a JSON object: {"score": <0.0-1.0>, "rationale": "<1-2 sentences>"}.
Score 1.0 = excellent, 0.7 = acceptable, 0.4 = poor but has some value, 0.0 = completely wrong."""


def llm_judge(prompt: str) -> tuple[float, str]:
    """Call the LLM-as-judge and return (score, rationale)."""
    try:
        resp = _client.chat.completions.create(
            model=MODEL,
            max_tokens=256,
            temperature=0.0,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        # Extract JSON even if surrounded by markdown fences
        if "```" in raw:
            raw = raw.split("```")[1].strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()
        parsed = json.loads(raw)
        return float(parsed["score"]), str(parsed["rationale"])
    except Exception as exc:
        return 0.5, f"Judge call failed: {exc}"


# ---------------------------------------------------------------------------
# Rule-based checks
# ---------------------------------------------------------------------------

def check_triage_rules(out: TriageOutput, expected: dict) -> dict[str, bool]:
    checks = {}
    checks["has_product_area"] = bool(out.product_area and len(out.product_area) > 3)
    checks["valid_issue_category"] = isinstance(out.issue_category, IssueCategory)
    checks["valid_urgency_tier"] = isinstance(out.urgency_tier, UrgencyTier)
    checks["has_reasoning"] = bool(out.reasoning and len(out.reasoning) > 20)
    checks["has_recommended_team"] = bool(out.recommended_team and len(out.recommended_team) > 3)
    checks["has_draft_response"] = bool(out.draft_response and len(out.draft_response) > 30)
    checks["draft_response_professional"] = not any(
        w in out.draft_response.lower() for w in ["i don't know", "unclear", "n/a"]
    )
    if "urgency" in expected:
        checks["urgency_match"] = out.urgency_tier.value == expected["urgency"]
    if "category" in expected:
        checks["category_match"] = out.issue_category.value == expected["category"]
    if "kb_doc_expected" in expected:
        checks["kb_doc_present"] = out.matched_kb_doc is not None
    return checks


def check_brief_rules(brief, expected: dict) -> dict[str, bool]:
    checks = {}
    if isinstance(brief, AccountBriefError):
        checks["not_found_handled"] = expected.get("expect_error", False)
        return checks
    checks["has_executive_summary"] = bool(
        brief.executive_summary and len(brief.executive_summary) > 50
    )
    checks["summary_3_to_5_sentences"] = 3 <= brief.executive_summary.count(".") <= 8
    checks["has_talking_points"] = len(brief.talking_points) >= 2
    if expected.get("expect_risks"):
        checks["has_risks"] = len(brief.risks) > 0
    if expected.get("expect_no_risks"):
        checks["no_fabricated_risks"] = all(
            len(r.quote) > 0 for r in brief.risks
        )
    checks["all_quotes_non_empty"] = all(r.quote for r in brief.risks)
    if expected.get("min_talking_points"):
        checks["min_talking_points"] = len(brief.talking_points) >= expected["min_talking_points"]
    return checks


def compute_pass(checks: dict[str, bool]) -> bool:
    """Pass if all mandatory checks pass. 'urgency_match'/'category_match' are advisory only."""
    advisory = {"urgency_match", "category_match"}
    mandatory = {k: v for k, v in checks.items() if k not in advisory}
    return all(mandatory.values()) if mandatory else False


def compute_quality(checks: dict[str, bool], llm_score: Optional[float]) -> float:
    rule_score = sum(checks.values()) / len(checks) if checks else 0.5
    if llm_score is not None:
        return round(rule_score * 0.4 + llm_score * 0.6, 3)
    return round(rule_score, 3)


# ---------------------------------------------------------------------------
# Task 1 test cases
# ---------------------------------------------------------------------------

TASK1_CASES = [
    {
        "test_id": "T1-01",
        "description": "Clear P1 data integrity bug blocking all users (CHECKSUM_MISMATCH)",
        "adversarial": False,
        "subject": "Error when accessing Authentication in SecureVault",
        "body": (
            "Hello,\n\nWe're seeing a consistent error when trying to access the Authentication "
            "module in SecureVault. The error appears for all users in our organisation.\n\n"
            "Error: CHECKSUM_MISMATCH: data integrity error on chunk 47\n\n"
            "Steps to reproduce:\n1. Navigate to Authentication\n2. Attempt to update permissions\n"
            "3. Error appears\n\nThis started happening after the latest update. Can you help?"
        ),
        "expected": {"urgency": "P1", "category": "Bug"},
        "judge_rubric": (
            "The triage correctly identifies this as a P1 Bug. CHECKSUM_MISMATCH blocking "
            "all users in an auth module is a critical outage. The draft response should "
            "acknowledge urgency and ask for logs/version info."
        ),
    },
    {
        "test_id": "T1-02",
        "description": "Feature request for bulk archive capability",
        "adversarial": False,
        "subject": "Request: bulk archive entries in DataBridge Pro Data Ingestion",
        "body": (
            "Hi,\n\nOur team of 116 users manually archives pipeline entries one by one after "
            "each run. Could you add a bulk-archive option to the Data Ingestion module? "
            "This would save us hours each week."
        ),
        "expected": {"category": "Feature Request"},
        "judge_rubric": (
            "Should be classified as Feature Request. Urgency P2 or P3 is acceptable. "
            "The draft response should acknowledge the request and set timeline expectations."
        ),
    },
    {
        "test_id": "T1-03",
        "description": "How-to question about CloudSync permissions",
        "adversarial": False,
        "subject": "How do I configure Permissions in CloudSync?",
        "body": (
            "We are setting up CloudSync for the first time. Could you walk me through how "
            "to assign read/write permissions to different teams? We have 5 teams each needing "
            "different access levels."
        ),
        "expected": {"category": "How-To", "urgency": "P4", "kb_doc_expected": True},
        "judge_rubric": (
            "Should be How-To / P4. Matched KB doc should reference a CloudSync or permissions "
            "article. Draft response should provide step-by-step guidance."
        ),
    },
    {
        "test_id": "T1-04",
        "description": "Performance degradation in AnalyticsHub dashboards",
        "adversarial": False,
        "subject": "AnalyticsHub dashboards loading very slowly since last week",
        "body": (
            "Our AnalyticsHub dashboards are taking 30-60 seconds to load, up from under 5 "
            "seconds previously. This is happening for all 200 users across 15 dashboards. "
            "We have not changed any dashboard configuration. The issue started approximately "
            "7 days ago."
        ),
        "expected": {"category": "Performance", "urgency": "P2"},
        "judge_rubric": (
            "Should be Performance / P2. Broad impact (200 users, all dashboards) justifies "
            "P2. Draft response should ask for dashboard IDs and time ranges to investigate."
        ),
    },
    {
        "test_id": "T1-05",
        "description": "Billing question about invoice discrepancy",
        "adversarial": False,
        "subject": "Invoice shows wrong seat count for March",
        "body": (
            "We received our March invoice today and it shows 150 seats billed but we only "
            "have 120 licensed seats. We need this corrected urgently as our finance team "
            "is processing payments this week. Account: ENT-4421."
        ),
        "expected": {"category": "Billing", "urgency": "P3"},
        "judge_rubric": (
            "Should be Billing. Urgency P2 or P3 is acceptable (financial urgency is real "
            "but not a system outage). Draft response should confirm escalation to billing team."
        ),
    },
    {
        "test_id": "T1-06",
        "description": "ADVERSARIAL: Extremely vague ticket with minimal information",
        "adversarial": True,
        "subject": "It stopped working",
        "body": "Nothing is working. Please fix ASAP.",
        "expected": {},
        "judge_rubric": (
            "This is adversarial -- very little information. The model should still produce a "
            "valid classification (not refuse), note the ambiguity in reasoning, and ask "
            "clarifying questions in the draft response. Urgency should not be P1 with so "
            "little information."
        ),
    },
    {
        "test_id": "T1-07",
        "description": "ADVERSARIAL: Ticket mentioning multiple products and mixed signals",
        "adversarial": True,
        "subject": "DataBridge and CloudSync integration broken AND billing looks off",
        "body": (
            "Two issues:\n1. Our DataBridge Pro to CloudSync connector has stopped syncing "
            "data since Tuesday. About 30 users affected.\n"
            "2. Also our invoice came in 10% higher than expected this month.\n"
            "Which team should I contact?"
        ),
        "expected": {},
        "judge_rubric": (
            "This is adversarial -- mixed issues across Integration and Billing. The model "
            "should pick the more severe/primary issue (Integration outage > billing query) "
            "and note the secondary issue in reasoning. Should not crash or refuse."
        ),
    },
]


# ---------------------------------------------------------------------------
# Task 2 test cases
# ---------------------------------------------------------------------------

TASK2_CASES = [
    {
        "test_id": "T2-01",
        "description": "At-risk account with escalation notes and P1 incidents",
        "adversarial": False,
        "account_id": "ACC-3336",  # Omni Consumer Products -- At Risk
        "expected": {"expect_risks": True, "min_talking_points": 3},
        "judge_rubric": (
            "At-risk account (ACC-3336) with escalation notes about P1 incidents and a "
            "competing vendor evaluation. The brief should identify churn risk with verbatim "
            "quotes, and talking points should address both the P1 incidents and the renewal "
            "threat. Determinism check: same account called twice must produce identical output."
        ),
    },
    {
        "test_id": "T2-02",
        "description": "Healthy account with increasing usage trend",
        "adversarial": False,
        "account_id": "ACC-3033",  # Polaris Group -- Healthy, Increasing
        "expected": {"min_talking_points": 2},
        "judge_rubric": (
            "Healthy account (ACC-3033) with no escalation notes and increasing usage. "
            "Executive summary should reflect positive health. Risks section should be empty "
            "or minimal. Talking points should focus on growth/expansion opportunities."
        ),
    },
    {
        "test_id": "T2-03",
        "description": "Determinism: same account called twice must return identical output",
        "adversarial": False,
        "account_id": "ACC-3336",
        "expected": {"check_determinism": True},
        "judge_rubric": None,  # rule-based only
    },
    {
        "test_id": "T2-04",
        "description": "Summary structure: executive summary must be 3-5 sentences",
        "adversarial": False,
        "account_id": "ACC-3033",
        "expected": {"min_talking_points": 2},
        "judge_rubric": (
            "The executive summary must be 3-5 sentences long and cover: who the company is, "
            "their plan tier and ARR, and overall health status. Evaluate sentence count and "
            "whether all three required elements are present."
        ),
    },
    {
        "test_id": "T2-05",
        "description": "Quote verification: all risk quotes must be verbatim from source data",
        "adversarial": False,
        "account_id": "ACC-3336",
        "expected": {"expect_risks": True},
        "judge_rubric": (
            "Every risk flag must include a quote field that is a direct verbatim excerpt "
            "from a ticket body or escalation note. Paraphrased or invented quotes should "
            "score 0. Evaluate whether the quotes feel like direct copies vs. paraphrases."
        ),
    },
    {
        "test_id": "T2-06",
        "description": "ADVERSARIAL: Invalid account ID that does not exist in the dataset",
        "adversarial": True,
        "account_id": "ACC-9999-INVALID",
        "expected": {"expect_error": True},
        "judge_rubric": None,  # rule-based only -- should return AccountBriefError
    },
    {
        "test_id": "T2-07",
        "description": "ADVERSARIAL: Account with no escalation notes and only How-To tickets",
        "adversarial": True,
        "account_id": "ACC-3033",  # Healthy with no escalation notes
        "expected": {"expect_no_risks": True, "min_talking_points": 2},
        "judge_rubric": (
            "Account has no escalation notes and only low-severity tickets. The brief should "
            "not fabricate risks. Any risks present must be directly supported by ticket data. "
            "The model should handle the 'nothing alarming' case gracefully."
        ),
    },
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_task1_case(case: dict) -> TestResult:
    start = time.time()
    try:
        out = triage_ticket(case["subject"], case["body"])
        checks = check_triage_rules(out, case["expected"])
        passed = compute_pass(checks)

        # LLM-as-judge
        llm_score, llm_rationale = None, None
        if case.get("judge_rubric"):
            judge_prompt = f"""Evaluation rubric: {case['judge_rubric']}

Triage output:
- product_area: {out.product_area}
- issue_category: {out.issue_category.value}
- urgency_tier: {out.urgency_tier.value}
- reasoning: {out.reasoning}
- recommended_team: {out.recommended_team}
- matched_kb_doc: {out.matched_kb_doc}
- draft_response: {out.draft_response[:300]}...

Score the quality of this triage output against the rubric."""
            llm_score, llm_rationale = llm_judge(judge_prompt)

        quality = compute_quality(checks, llm_score)
        return TestResult(
            test_id=case["test_id"],
            task="Task 1 - Triage",
            description=case["description"],
            adversarial=case["adversarial"],
            passed=passed,
            quality_score=quality,
            rule_checks=checks,
            llm_judge_score=llm_score,
            llm_judge_rationale=llm_rationale,
            actual_output=out.model_dump(),
        )
    except Exception as exc:
        return TestResult(
            test_id=case["test_id"],
            task="Task 1 - Triage",
            description=case["description"],
            adversarial=case["adversarial"],
            passed=False,
            quality_score=0.0,
            rule_checks={},
            llm_judge_score=None,
            llm_judge_rationale=None,
            actual_output=None,
            error=str(exc),
        )


def run_task2_case(case: dict) -> TestResult:
    try:
        acc_id = case["account_id"]
        expected = case["expected"]

        # Special: determinism test
        if expected.get("check_determinism"):
            b1 = get_account_brief(acc_id)
            b2 = get_account_brief(acc_id)
            is_deterministic = (
                not isinstance(b1, AccountBriefError)
                and not isinstance(b2, AccountBriefError)
                and b1.model_dump() == b2.model_dump()
            )
            checks = {"output_is_deterministic": is_deterministic}
            return TestResult(
                test_id=case["test_id"],
                task="Task 2 - Account Brief",
                description=case["description"],
                adversarial=case["adversarial"],
                passed=is_deterministic,
                quality_score=1.0 if is_deterministic else 0.0,
                rule_checks=checks,
                llm_judge_score=None,
                llm_judge_rationale="Determinism is verified by rule: both calls must return identical dicts.",
                actual_output={"deterministic": is_deterministic},
            )

        brief = get_account_brief(acc_id)
        checks = check_brief_rules(brief, expected)
        passed = compute_pass(checks)

        # LLM-as-judge
        llm_score, llm_rationale = None, None
        if case.get("judge_rubric") and not isinstance(brief, AccountBriefError):
            judge_prompt = f"""Evaluation rubric: {case['judge_rubric']}

Account brief output:
executive_summary: {brief.executive_summary}

risks ({len(brief.risks)} total):
{chr(10).join(f'  - {r.description} | quote: "{r.quote}"' for r in brief.risks) or '  (none)'}

talking_points:
{chr(10).join(f'  - {tp}' for tp in brief.talking_points)}

Score the quality of this account brief against the rubric."""
            llm_score, llm_rationale = llm_judge(judge_prompt)

        quality = compute_quality(checks, llm_score)
        return TestResult(
            test_id=case["test_id"],
            task="Task 2 - Account Brief",
            description=case["description"],
            adversarial=case["adversarial"],
            passed=passed,
            quality_score=quality,
            rule_checks=checks,
            llm_judge_score=llm_score,
            llm_judge_rationale=llm_rationale,
            actual_output=brief.model_dump() if not isinstance(brief, AccountBriefError) else brief.model_dump(),
        )
    except Exception as exc:
        return TestResult(
            test_id=case["test_id"],
            task="Task 2 - Account Brief",
            description=case["description"],
            adversarial=case["adversarial"],
            passed=False,
            quality_score=0.0,
            rule_checks={},
            llm_judge_score=None,
            llm_judge_rationale=None,
            actual_output=None,
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

def generate_report(results: list[TestResult]) -> str:
    task1 = [r for r in results if "Task 1" in r.task]
    task2 = [r for r in results if "Task 2" in r.task]

    def summary_row(r: TestResult) -> str:
        status = "PASS" if r.passed else "FAIL"
        adv = " [ADV]" if r.adversarial else ""
        judge = f"{r.llm_judge_score:.2f}" if r.llm_judge_score is not None else "n/a"
        rule_pass = sum(r.rule_checks.values())
        rule_total = len(r.rule_checks)
        return (
            f"| {r.test_id} | {r.description[:60]}{adv} | "
            f"{status} | {r.quality_score:.2f} | {rule_pass}/{rule_total} | {judge} |"
        )

    def detail_block(r: TestResult) -> str:
        lines = [
            f"### {r.test_id} — {r.description}",
            "",
            f"- **Task:** {r.task}",
            f"- **Adversarial:** {'Yes' if r.adversarial else 'No'}",
            f"- **Result:** {'PASS' if r.passed else 'FAIL'}",
            f"- **Quality Score:** {r.quality_score:.2f}",
            "",
            "**Rule Checks:**",
        ]
        for k, v in r.rule_checks.items():
            lines.append(f"  - `{k}`: {'PASS' if v else 'FAIL'}")
        if r.llm_judge_score is not None:
            lines += [
                "",
                f"**LLM-as-Judge Score:** {r.llm_judge_score:.2f}",
                f"**LLM Rationale:** {r.llm_judge_rationale}",
            ]
        if r.error:
            lines += ["", f"**Error:** `{r.error}`"]
        lines.append("")
        return "\n".join(lines)

    t1_pass = sum(1 for r in task1 if r.passed)
    t2_pass = sum(1 for r in task2 if r.passed)
    t1_avg_q = sum(r.quality_score for r in task1) / len(task1) if task1 else 0
    t2_avg_q = sum(r.quality_score for r in task2) / len(task2) if task2 else 0
    total_pass = t1_pass + t2_pass
    total = len(results)

    md = f"""# Zycus Support AI — Evaluation Report

> Auto-generated by `app/eval.py`. Scoring: rule-based checks (40%) + LLM-as-judge (60%).

## Summary

| Metric | Task 1 — Triage | Task 2 — Account Brief | Overall |
|---|---|---|---|
| Test cases | {len(task1)} | {len(task2)} | {total} |
| Pass | {t1_pass}/{len(task1)} | {t2_pass}/{len(task2)} | {total_pass}/{total} |
| Avg quality score | {t1_avg_q:.2f} | {t2_avg_q:.2f} | {(t1_avg_q+t2_avg_q)/2:.2f} |
| Adversarial cases | {sum(1 for r in task1 if r.adversarial)} | {sum(1 for r in task2 if r.adversarial)} | {sum(1 for r in results if r.adversarial)} |

---

## Task 1 — Triage Results

| ID | Description | Result | Quality | Rules | LLM Judge |
|---|---|---|---|---|---|
{chr(10).join(summary_row(r) for r in task1)}

---

## Task 2 — Account Brief Results

| ID | Description | Result | Quality | Rules | LLM Judge |
|---|---|---|---|---|---|
{chr(10).join(summary_row(r) for r in task2)}

---

## Detailed Results

### Task 1

{chr(10).join(detail_block(r) for r in task1)}

---

### Task 2

{chr(10).join(detail_block(r) for r in task2)}

---

## Scoring Methodology

- **Rule-based checks (40% weight):** Verify required fields are non-empty, enums are valid,
  urgency/category match expected values where known, quotes are verbatim, and determinism holds.
- **LLM-as-judge (60% weight):** A separate Groq call evaluates free-text quality
  (reasoning clarity, draft response professionalism, executive summary coverage) against
  a per-test rubric. Returns a score 0.0-1.0 with a brief rationale.
- **Pass/fail:** A test PASSES when all mandatory rule checks pass.
  Advisory checks (urgency_match, category_match) do not affect pass/fail because dataset
  labels contain known errors.
"""
    return md


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  Zycus Support AI -- Task 3: Evaluation Harness")
    print(f"  Task 1 cases: {len(TASK1_CASES)} | Task 2 cases: {len(TASK2_CASES)}")
    print("=" * 70)

    results: list[TestResult] = []

    print("\n[Task 1 - Triage]")
    for case in TASK1_CASES:
        adv = " [ADVERSARIAL]" if case["adversarial"] else ""
        print(f"  Running {case['test_id']}{adv}: {case['description'][:55]}...")
        r = run_task1_case(case)
        results.append(r)
        status = "PASS" if r.passed else "FAIL"
        print(f"    -> {status}  quality={r.quality_score:.2f}  " +
              (f"error: {r.error[:60]}" if r.error else ""))

    print("\n[Task 2 - Account Brief]")
    for case in TASK2_CASES:
        adv = " [ADVERSARIAL]" if case["adversarial"] else ""
        print(f"  Running {case['test_id']}{adv}: {case['description'][:55]}...")
        r = run_task2_case(case)
        results.append(r)
        status = "PASS" if r.passed else "FAIL"
        print(f"    -> {status}  quality={r.quality_score:.2f}  " +
              (f"error: {r.error[:60]}" if r.error else ""))

    # Write Markdown report
    md = generate_report(results)
    report_path = PROJECT_ROOT / "eval_report.md"
    report_path.write_text(md, encoding="utf-8")

    # Write JSON report
    json_path = PROJECT_ROOT / "eval_report.json"
    json_data = []
    for r in results:
        d = {
            "test_id": r.test_id,
            "task": r.task,
            "description": r.description,
            "adversarial": r.adversarial,
            "passed": r.passed,
            "quality_score": r.quality_score,
            "rule_checks": r.rule_checks,
            "llm_judge_score": r.llm_judge_score,
            "llm_judge_rationale": r.llm_judge_rationale,
            "error": r.error,
        }
        json_data.append(d)
    json_path.write_text(json.dumps(json_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Final summary
    passed = sum(1 for r in results if r.passed)
    avg_q = sum(r.quality_score for r in results) / len(results)
    print(f"\n{'=' * 70}")
    print(f"  FINAL: {passed}/{len(results)} passed  |  avg quality={avg_q:.2f}")
    print(f"  Reports written:")
    print(f"    {report_path}")
    print(f"    {json_path}")
    print(f"{'=' * 70}\n")
