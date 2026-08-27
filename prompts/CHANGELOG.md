# Prompt Changelog

This changelog tracks all changes and versions for the system prompts used by the Zycus Support AI agents.

---

## [Triage Agent Prompt (Task 1)]

### Version 1.1.0 (2026-08-27)
- Added explicit handling guidelines for adversarial cases:
  - Vague/minimal tickets (e.g., "It stopped working") are mapped to low urgency (P4) with a polite request for details in the draft response.
  - Mixed-signal tickets are routed based on the primary, most severe technical issue.
- Structured notes section to avoid model confusion on ambiguous inputs.

### Version 1.0.0 (2026-08-27)
- Initial baseline prompt extracted from `app/triage.py`.
- Defines product area, issue category, urgency tier, recommended team routing, and draft response structure.

---

## [Account Health Summarizer Prompt (Task 2)]

### Version 1.1.0 (2026-08-27)
- Added guidance for healthy accounts:
  - Do not fabricate risks if there are no escalation notes or severe tickets.
  - Refocused talking points on growth, feature adoption, and expansion.
- Reinforce strict 3-5 sentence count constraint for the executive summary.

### Version 1.0.0 (2026-08-27)
- Initial baseline prompt extracted from `app/summarizer.py`.
- Specifies executive summary, verbatim ticket/escalation risks, and TAM talking points.
