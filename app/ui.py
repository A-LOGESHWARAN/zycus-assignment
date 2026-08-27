import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import json
import subprocess
from pathlib import Path
import pandas as pd
from app.triage import triage_ticket
from app.summarizer import get_account_brief
from app.data_loader import ACCOUNTS, KB_DIR
from app.prompt_manager import list_versions, load_prompt, DEFAULT_VERSIONS


st.set_page_config(
    page_title="Zycus Support AI TAM Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    /* Main Layout */
    .reportview-container {
        background: var(--background-color);
    }
    
    /* Premium Cards & Badges */
    .premium-card {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        border-left: 5px solid #6366f1;
        margin-bottom: 20px;
    }
    
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        text-align: center;
        margin-right: 5px;
    }
    
    /* Urgency Badges */
    .urgency-P1 { background-color: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .urgency-P2 { background-color: #ffedd5; color: #9a3412; border: 1px solid #fed7aa; }
    .urgency-P3 { background-color: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
    .urgency-P4 { background-color: #dcfce7; color: #166534; border: 1px solid #86efac; }
    
    /* Health Badges */
    .health-healthy { background-color: #dcfce7; color: #166534; }
    .health-at-risk { background-color: #ffedd5; color: #9a3412; }
    .health-churning { background-color: #fee2e2; color: #991b1b; }
    .health-new { background-color: #f3e8ff; color: #6b21a8; }
    
    /* Text styling */
    .metric-label {
        font-size: 0.9rem;
        color: #888888;
        font-weight: 500;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text-color);
    }
    
    .quote-box {
        background-color: var(--background-color);
        border-left: 4px solid #6366f1;
        padding: 10px 15px;
        font-style: italic;
        color: var(--text-color);
        margin: 10px 0;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)


def render_badge(text: str, badge_type: str):
    return f'<span class="status-badge {badge_type}">{text}</span>'


with st.sidebar:
    st.title("🤖 Zycus Support AI")
    st.markdown("### Technical Account Manager Console")
    
    navigation = st.radio(
        "Navigate to:",
        ["🎫 Ticket Triage", "📊 Account Health Brief", "🧪 Evaluation Dashboard", "⚙️ Prompt Registry & Changelog"]
    )
    
    st.divider()
    st.info("System is configured to run on **Groq LLM** with structured function-calling schemas.")


if navigation == "🎫 Ticket Triage":
    st.title("🎫 Ticket Triage Agent")
    st.subheader("Automatically categorize, prioritize, and draft responses for incoming tickets.")

    sample_tickets = {
        "Custom...": {"subject": "", "body": ""},
        "SecureVault Auth Bug (P1)": {
            "subject": "Error when accessing Authentication in SecureVault",
            "body": "Hello,\n\nWe're seeing a consistent error when trying to access the Authentication module in SecureVault. The error appears for all users in our organisation.\n\nError: CHECKSUM_MISMATCH: data integrity error on chunk 47\n\nSteps to reproduce:\n1. Navigate to Authentication\n2. Attempt to update permissions\n3. Error appears\n\nThis started happening after the latest update. Can you help?"
        },
        "DataBridge Feature Request (P3)": {
            "subject": "Request: bulk archive entries in DataBridge Pro Data Ingestion",
            "body": "Hi,\n\nOur team of 116 users manually archives pipeline entries one by one after each run. Could you add a bulk-archive option to the Data Ingestion module? This would save us hours each week."
        },
        "CloudSync How-To Query (P4)": {
            "subject": "How do I configure Permissions in CloudSync?",
            "body": "We are setting up CloudSync for the first time. Could you walk me through how to assign read/write permissions to different teams? We have 5 teams each needing different access levels."
        },
        "Vague Adversarial Ticket": {
            "subject": "It stopped working",
            "body": "Nothing is working. Please fix ASAP."
        }
    }
    
    selected_sample = st.selectbox("Load Sample Ticket:", list(sample_tickets.keys()))
    sample_data = sample_tickets[selected_sample]
    
    col_l, col_r = st.columns([2, 1])
    
    with col_l:
        subject = st.text_input("Ticket Subject:", value=sample_data["subject"], placeholder="e.g. Database connection timeouts in DataBridge Pro")
        body = st.text_area("Ticket Body:", value=sample_data["body"], height=200, placeholder="Provide the details of the customer issue...")
        
    with col_r:
        triage_versions = list_versions("triage")
        selected_version = st.selectbox(
            "Prompt Version:", 
            triage_versions, 
            index=triage_versions.index(DEFAULT_VERSIONS["triage"])
        )
        st.markdown(f"**Loaded Version Details:**")
        if selected_version == "1.1.0":
            st.success("v1.1.0: Active Adversarial Handling Enabled")
        else:
            st.warning("v1.0.0: Baseline Prompt")
            
        triage_button = st.button("🚀 Analyze & Triage Ticket", use_container_width=True, type="primary")

    if triage_button:
        if not subject or not body:
            st.error("Please provide both a ticket subject and body.")
        else:
            with st.spinner("Retrieving KB doc and executing triage agent..."):
                try:
                    result = triage_ticket(subject, body, prompt_version=selected_version)
                    
                    st.divider()
                    st.success("Triage Completed Successfully!")
                    
                    # Columns for key metadata badges
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.markdown(f"**Urgency Tier**")
                        badge_style = f"urgency-{result.urgency_tier.value}"
                        st.markdown(render_badge(result.urgency_tier.value, badge_style), unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"**Issue Category**")
                        st.markdown(render_badge(result.issue_category.value, "health-new"), unsafe_allow_html=True)
                    with col3:
                        st.markdown(f"**Product Area**")
                        st.markdown(f"`{result.product_area}`")
                    with col4:
                        st.markdown(f"**Recommended Team**")
                        st.markdown(f"`{result.recommended_team}`")
                        
                    st.markdown("### 📝 Agent Reasoning")
                    st.info(result.reasoning)
                    
                    st.markdown("### ✉️ Draft Support Response")
                    st.text_area("This response is pre-drafted based on KB guidelines and can be sent directly to the customer:", value=result.draft_response, height=180)
                    
                    if result.matched_kb_doc:
                        st.markdown(f"### 📖 Matched Knowledge Base Document: `{result.matched_kb_doc}`")
                        kb_file = KB_DIR / result.matched_kb_doc
                        if kb_file.exists():
                            with st.expander("View Matched KB Document Content"):
                                st.markdown(kb_file.read_text(encoding="utf-8"))
                        else:
                            st.warning(f"KB Document '{result.matched_kb_doc}' referenced, but file not found in paths.")
                    else:
                        st.markdown("### 📖 Matched Knowledge Base Document")
                        st.caption("No specific KB excerpt matched the relevance threshold.")
                except Exception as e:
                    st.error(f"Error during triage execution: {e}")

# ---------------------------------------------------------------------------
# View 2: TAM Account Health Summarizer (Task 2)
# ---------------------------------------------------------------------------
elif navigation == "📊 Account Health Brief":
    st.title("📊 TAM Account Health Summarizer")
    st.subheader("Auto-generate a concise account brief containing recent ticket activity, risks, and talking points.")
    
    # Load all accounts from dataset to show details
    account_options = [f"{a['account_id']} - {a['company']}" for a in ACCOUNTS]
    selected_acc = st.selectbox("Select Customer Account:", account_options)
    account_id = selected_acc.split(" - ")[0]
    
    col_l, col_r = st.columns([2, 1])
    
    with col_l:
        st.markdown(f"### Current Account Context (from database)")
        acc_data = next(a for a in ACCOUNTS if a["account_id"] == account_id)
        
        # Display account specs in columns
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.markdown(f'<div class="metric-label">ARR (USD)</div><div class="metric-value">${acc_data["arr_usd"]:,}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-label">Health Status</div><div class="status-badge health-{acc_data["health_status"].lower().replace(" ", "-")}">{acc_data["health_status"]}</div>', unsafe_allow_html=True)
        with m_col2:
            st.markdown(f'<div class="metric-label">Seats (Active/Licensed)</div><div class="metric-value">{acc_data["seats_active"]} / {acc_data["seats_licensed"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-label">Usage Trend</div><div class="status-badge health-new">{acc_data["usage_trend"]}</div>', unsafe_allow_html=True)
        with m_col3:
            st.markdown(f'<div class="metric-label">Technical Account Manager</div><div class="metric-value">{acc_data["tam"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-label">Open Tickets (P1 last 30d)</div><div class="metric-value">{acc_data["open_tickets"]} ({acc_data["p1_tickets_last_30d"]})</div>', unsafe_allow_html=True)
            
    with col_r:
        summarizer_versions = list_versions("summarizer")
        selected_version = st.selectbox(
            "Prompt Version:", 
            summarizer_versions, 
            index=summarizer_versions.index(DEFAULT_VERSIONS["summarizer"])
        )
        st.markdown(f"**Loaded Version Details:**")
        if selected_version == "1.1.0":
            st.success("v1.1.0: Active Healthy Account Guard Enabled")
        else:
            st.warning("v1.0.0: Baseline Prompt")
            
        brief_button = st.button("📊 Generate Brief", use_container_width=True, type="primary")
        
    if brief_button:
        with st.spinner("Generating brief (checking cache, running reasoning pipeline)..."):
            try:
                brief = get_account_brief(account_id, prompt_version=selected_version)
                
                st.divider()
                st.success("Account Health Brief Generated!")
                
                # Render the Brief
                st.markdown("### 📋 Executive Summary")
                st.markdown(f'<div class="premium-card">{brief.executive_summary}</div>', unsafe_allow_html=True)
                
                col_risks, col_tp = st.columns(2)
                
                with col_risks:
                    st.markdown("### ⚠️ Identified Churn Risks & Escalations")
                    if not brief.risks:
                        st.info("No active risks identified for this account.")
                    else:
                        for idx, risk in enumerate(brief.risks):
                            source = f"Ticket: {risk.source_ticket_id}" if risk.source_ticket_id else "Escalation Notes"
                            st.markdown(f"""
                            **Risk #{idx+1}: {risk.description}**  
                            *Source: {source}*
                            <div class="quote-box">"{risk.quote}"</div>
                            """, unsafe_allow_html=True)
                            
                with col_tp:
                    st.markdown("### 💬 Recommended TAM Talking Points")
                    if not brief.talking_points:
                        st.info("No special talking points needed.")
                    else:
                        for tp in brief.talking_points:
                            st.markdown(f"- [ ] {tp}")
                            
            except Exception as e:
                st.error(f"Error generating brief: {e}")

# ---------------------------------------------------------------------------
# View 3: Evaluation Harness Dashboard (Task 3)
# ---------------------------------------------------------------------------
elif navigation == "🧪 Evaluation Dashboard":
    st.title("🧪 Evaluation Dashboard")
    st.subheader("Visualized test metrics, rule check statuses, and LLM-as-judge scores.")
    
    report_json_path = Path("eval_report.json")
    
    # Load existing report or allow running it
    results_data = None
    if report_json_path.exists():
        try:
            with open(report_json_path, encoding="utf-8") as f:
                results_data = json.load(f)
        except Exception as e:
            st.error(f"Error reading evaluation report: {e}")
            
    # Subprocess execution callback
    def run_eval_subprocess():
        with st.spinner("Executing Python evaluation harness script... This may take up to 2 minutes..."):
            try:
                proc = subprocess.run(
                    ["python", "-m", "app.eval"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True
                )
                st.success("Evaluation harness completed successfully! Reloading results...")
                st.toast("Evaluation report rewritten!")
                return True
            except Exception as ex:
                st.error(f"Harness run failed: {ex}")
                return False
                
    st.sidebar.divider()
    if st.sidebar.button("🧪 Re-run Evaluation Harness", type="primary", use_container_width=True):
        if run_eval_subprocess():
            # Refresh data
            try:
                with open(report_json_path, encoding="utf-8") as f:
                    results_data = json.load(f)
            except:
                pass

    if results_data is None:
        st.warning("No evaluation report found. Click 'Re-run Evaluation Harness' to generate the first evaluation results.")
    else:
        # Compute summary stats
        passed = sum(1 for r in results_data if r["passed"])
        total = len(results_data)
        avg_quality = sum(r["quality_score"] for r in results_data) / total if total else 0
        adversarial = sum(1 for r in results_data if r["adversarial"])
        
        # Display stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Test Cases", total)
        with col2:
            st.metric("Pass Rate", f"{passed}/{total} ({100*passed//total if total else 0}%)")
        with col3:
            st.metric("Average Quality Score", f"{avg_quality:.2f} / 1.00")
        with col4:
            st.metric("Adversarial Scored Cases", adversarial)
            
        st.divider()
        
        # Filters
        st.markdown("### Detailed Test Results")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            task_filter = st.selectbox("Filter by Task:", ["All Tasks", "Task 1 - Triage", "Task 2 - Account Brief"])
        with f_col2:
            status_filter = st.selectbox("Filter by Status:", ["All Results", "PASS Only", "FAIL Only"])
            
        filtered_results = results_data
        if task_filter != "All Tasks":
            filtered_results = [r for r in filtered_results if r["task"] == task_filter]
        if status_filter == "PASS Only":
            filtered_results = [r for r in filtered_results if r["passed"]]
        elif status_filter == "FAIL Only":
            filtered_results = [r for r in filtered_results if not r["passed"]]
            
        # Display Table
        table_rows = []
        for r in filtered_results:
            table_rows.append({
                "Test ID": r["test_id"],
                "Task": r["task"],
                "Description": r["description"],
                "Adversarial": "Yes" if r["adversarial"] else "No",
                "Status": "✅ PASS" if r["passed"] else "❌ FAIL",
                "Quality Score": f"{r['quality_score']:.2f}",
                "LLM Judge": f"{r['llm_judge_score']:.2f}" if r["llm_judge_score"] is not None else "n/a"
            })
            
        if table_rows:
            df = pd.DataFrame(table_rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            # Details accordion
            st.markdown("### Expand Case Details")
            for r in filtered_results:
                status_emoji = "✅" if r["passed"] else "❌"
                with st.expander(f"{status_emoji} {r['test_id']}: {r['description']}"):
                    col_det_l, col_det_r = st.columns(2)
                    with col_det_l:
                        st.markdown("**Rule Check Failures / Passes:**")
                        for check_name, check_val in r["rule_checks"].items():
                            emoji = "🟩 PASS" if check_val else "🟥 FAIL"
                            st.markdown(f"- {emoji} : `{check_name}`")
                    with col_det_r:
                        st.markdown("**LLM-as-Judge Feedback:**")
                        if r["llm_judge_score"] is not None:
                            st.markdown(f"**Score:** `{r['llm_judge_score']:.2f}`")
                            st.markdown(f"**Rationale:** {r['llm_judge_rationale']}")
                        else:
                            st.caption("Skipped or rule-based verification only.")
                        if r["error"]:
                            st.error(f"Runtime Error: {r['error']}")
        else:
            st.info("No test cases match the chosen filters.")

# ---------------------------------------------------------------------------
# View 4: Prompt Registry (Bonus)
# ---------------------------------------------------------------------------
elif navigation == "⚙️ Prompt Registry & Changelog":
    st.title("⚙️ Prompt Registry & Versioning")
    st.subheader("Manage and compare system prompts for both Task 1 and Task 2 models.")
    
    task_choice = st.selectbox("Select Prompt Registry Task:", ["triage", "summarizer"])
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Version 1.0.0 (Baseline)")
        try:
            v1_content = load_prompt(task_choice, "1.0.0")
            st.text_area("Baseline System Prompt text:", v1_content, height=450, disabled=True, key="v100_txt")
        except Exception as e:
            st.error(f"Error loading v1.0.0: {e}")
            
    with col2:
        st.markdown("### Version 1.1.0 (Optimized)")
        try:
            v2_content = load_prompt(task_choice, "1.1.0")
            st.text_area("Optimized System Prompt text:", v2_content, height=450, disabled=True, key="v110_txt")
        except Exception as e:
            st.error(f"Error loading v1.1.0: {e}")
            
    st.divider()
    st.markdown("## 📜 Registry Prompt Changelog (`prompts/CHANGELOG.md`)")
    changelog_path = Path("prompts/CHANGELOG.md")
    if changelog_path.exists():
        st.markdown(changelog_path.read_text(encoding="utf-8"))
    else:
        st.warning("CHANGELOG.md file is missing from prompts folder.")
