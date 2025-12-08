------ Code v2 ------

# emr_app.py
# EMR Dashboard using Streamlit + MySQL
# Minimal UI inspired by Cartier LOVE configurator
# LLM integrations: overview narrative, patient summaries, data assistant

import streamlit as st
import pandas as pd
import numpy as np
import mysql.connector
from mysql.connector import Error
import plotly.express as px  # for charts
import json
import re
from textwrap import dedent

# LLM client (OpenAI)
from openai import OpenAI

# -----------------------------
# LLM helpers
# -----------------------------

def get_llm_client():
    """
    Local testing version: hardcode your API key here.

    IMPORTANT:
    - Replace PASTE_YOUR_OPENAI_API_KEY_HERE with your actual key.
    - Do NOT commit this file to GitHub or share it with the key inside.
    """
    client = OpenAI(
        api_key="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"  # <- paste your key here
    )
    return client


def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    """
    Generic helper to call an LLM and return the assistant's text reply.
    """
    try:
        client = get_llm_client()
        resp = client.chat.completions.create(
            model="gpt-4.1-mini",  # adjust model name as needed
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"⚠️ LLM error: {e}"


# Rough schema description extracted from this app's queries.
EMR_SCHEMA_DESCRIPTION = dedent("""
Tables (MySQL):

1) patients
   - patient_id (PK, int)
   - first_name (varchar)
   - last_name (varchar)
   - gender (varchar)
   - date_of_birth (date)
   - contact_number (varchar)
   - address (varchar)
   - registration_date (date)
   - insurance_provider (varchar)
   - insurance_number (varchar)
   - email (varchar)

2) doctors
   - doctor_id (PK, int)
   - first_name (varchar)
   - last_name (varchar)
   - specialization (varchar)
   - phone_number (varchar)
   - years_experience (int)
   - hospital_branch (varchar)
   - email (varchar)

3) appointments
   - appointment_id (PK, int)
   - patient_id (FK -> patients.patient_id)
   - doctor_id (FK -> doctors.doctor_id)
   - appointment_date (date)
   - appointment_time (time)
   - reason_for_visit (varchar)
   - status (varchar)   -- e.g. Scheduled, Completed, Cancelled

4) treatments
   - treatment_id (PK, int)
   - appointment_id (FK -> appointments.appointment_id)
   - treatment_type (varchar)
   - description (text)
   - cost (decimal)
   - treatment_date (date)

5) billing
   - bill_id (PK, int)
   - patient_id (FK -> patients.patient_id)
   - treatment_id (FK -> treatments.treatment_id)
   - bill_date (date)
   - amount (decimal)
   - payment_method (varchar)
   - payment_status (varchar) -- e.g. Paid, Pending, Rejected
""")


def is_safe_select_sql(sql: str) -> bool:
    """
    VERY relaxed safety check for classroom/demo use.

    - Must start with SELECT (ignoring leading whitespace, case-insensitive)
    - At most one statement (no extra ';' in the middle)
    """
    if not sql:
        return False

    text = sql.strip()

    # Allow one optional trailing semicolon
    # Reject any ';' before the final character
    if ";" in text[:-1]:
        return False

    # Check it starts with SELECT
    return text.lstrip().lower().startswith("select")


def generate_sql_from_question(question: str) -> str:
    """
    Uses the LLM to turn a natural language question into a safe, read-only
    SQL SELECT against the EMR schema.

    Robustness:
    - Strips code fences
    - Extracts the first SELECT statement with regex
    - Trims at the first ';'
    """
    system_prompt = dedent("""
        You are a careful MySQL query generator for a clinical EMR analytics tool.

        You must:
        - ONLY produce a single MySQL SELECT statement.
        - NEVER modify data (no INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE, GRANT, REVOKE, etc.).
        - Use only the tables and columns described in the schema.
        - Use LIMIT 50 by default unless the user explicitly asks for a small number.
        - Prefer INNER JOINs on foreign keys that are obvious from the schema.
        - Do not explain the query. Output ONLY the SQL statement, nothing else.
    """) + "\n\nSchema:\n" + EMR_SCHEMA_DESCRIPTION

    user_prompt = dedent(f"""
        User question:

        {question}

        Return ONLY a single, syntactically valid MySQL SELECT statement,
        no backticks, no explanation, no comments.
    """)

    raw = call_llm(system_prompt, user_prompt, temperature=0.0)
    if raw is None:
        return "ERROR: LLM did not return any text."

    # If call_llm returned an explicit error message, surface it
    if isinstance(raw, str) and raw.strip().startswith("⚠️ LLM error"):
        return raw

    sql_text = raw.strip()

    # Strip code fences like ```sql ... ``` or ``` ... ```
    if sql_text.startswith("```"):
        # remove leading ```sql or ``` and trailing ```
        sql_text = re.sub(r"^```[a-zA-Z]*", "", sql_text).strip()
        sql_text = re.sub(r"```$", "", sql_text).strip()

    # Extract first SELECT statement from the text, in case the model added extra words
    match = re.search(r"(?is)\bselect\b[\s\S]*", sql_text)
    if match:
        sql = match.group(0).strip()
    else:
        # fallback: use everything as-is
        sql = sql_text

    # If there is a semicolon, keep only the first statement
    if ";" in sql:
        sql = sql.split(";", 1)[0].strip()

    # Final safety check (very relaxed)
    if not is_safe_select_sql(sql):
        return "ERROR: Generated SQL was rejected by safety checks."

    return sql


def summarize_query_results(question: str, sql: str, df: pd.DataFrame) -> str:
    """
    Uses the LLM to summarize a pandas DataFrame result in the context of the user's question.
    """
    if df is None or df.empty:
        return "No rows returned for this query."

    # Limit rows and columns to keep the prompt bounded
    limited_df = df.head(50)
    table_json = limited_df.to_json(orient="records", date_format="iso")

    system_prompt = dedent("""
        You are a clinical data analyst. You receive:
        - A user's question about EMR data.
        - The SQL query used to answer it.
        - A small JSON table of query results.

        Your job:
        - Briefly (3–6 bullet points) answer the question using ONLY the data in the JSON.
        - Be precise and neutral. Do not speculate beyond the data.
        - If the data does not really answer the question, say that explicitly.
    """)

    user_prompt = dedent(f"""
        User question: {question}

        SQL query:
        {sql}

        JSON rows (up to 50):
        {table_json}

        Provide a short explanation for a non-technical clinician.
    """)

    return call_llm(system_prompt, user_prompt, temperature=0.2)


def build_overview_context(df_pat, df_doc, df_app, reasons_df, doctors_df, recurrent_df, apps_month_df):
    """
    Build a compact JSON string summarizing the Overview page metrics for LLM narrative.
    """
    def df_to_records(df, limit=10):
        if df is None or df.empty:
            return []
        return df.head(limit).to_dict(orient="records")

    context = {
        "counts": {
            "patients": int(df_pat["n"][0]) if df_pat is not None and not df_pat.empty else None,
            "doctors": int(df_doc["n"][0]) if df_doc is not None and not df_doc.empty else None,
            "appointments": int(df_app["n"][0]) if df_app is not None and not df_app.empty else None,
        },
        "reasons_for_visit": df_to_records(reasons_df, limit=10),
        "top_doctors_by_appointments": df_to_records(doctors_df, limit=10),
        "recurrent_patients": df_to_records(recurrent_df, limit=10),
        "appointments_per_month": df_to_records(apps_month_df, limit=24),
    }

    return json.dumps(context, default=str, indent=2)


def build_patient_context(patient_row: pd.Series,
                          appointments_df: pd.DataFrame,
                          treatments_df: pd.DataFrame,
                          billing_df: pd.DataFrame) -> str:
    """
    Convert a single patient's data and related rows into a structured text context
    for the LLM to summarize clinically.
    """
    patient_block = {
        "patient": patient_row.to_dict(),
        "appointments": appointments_df.to_dict(orient="records"),
        "treatments": treatments_df.to_dict(orient="records"),
        "billing": billing_df.to_dict(orient="records"),
    }
    return json.dumps(patient_block, default=str, indent=2)


# -----------------------------
# Page / app configuration
# -----------------------------
st.set_page_config(
    page_title="EMR Configurator",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Custom CSS – minimalist, light, typographic
# -----------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&display=swap');

* {
    font-family: 'Space Grotesk', system-ui, -apple-system, BlinkMacSystemFont,
                 'Segoe UI', sans-serif !important;
}

/* Background */
[data-testid="stAppViewContainer"] {
    background: #f3f3f3;
    color: #111111;
}

.main .block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

header, footer {
    background: transparent !important;
}

#MainMenu {
    visibility: hidden;
}

/* Sidebar – very minimal */
[data-testid="stSidebar"] {
    background: #f5f5f5;
    border-right: 1px solid #e2e2e2;
}

[data-testid="stSidebar"] * {
    color: #111111 !important;
}

.sidebar-brand {
    padding: 1.2rem 0 0.7rem 0;
    border-bottom: 1px solid #e1e1e1;
    margin-bottom: 1rem;
}

.sidebar-logo {
    font-size: 1.25rem;
    letter-spacing: 0.26em;
    text-transform: uppercase;
    font-weight: 500;
}

.sidebar-subtitle {
    font-size: 0.78rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #7b7b7b;
    margin-top: 0.3rem;
}

.sidebar-status {
    font-size: 0.75rem;
    margin-top: 0.9rem;
    padding: 0.4rem 0.8rem;
    border-radius: 999px;
    border: 1px solid #e1e1e1;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: #ffffff;
}

.sidebar-status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #16a34a;
}

/* Main frame – like the Cartier panel */
.frame {
    background: #ffffff;
    border-radius: 24px;
    border: 1px solid #e3e3e3;
    box-shadow: 0 24px 60px rgba(15, 15, 15, 0.06);
    padding: 0;
    overflow: hidden;
}

/* Hero split panel */
.hero {
    display: grid;
    grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
    border-bottom: 1px solid #eeeeee;
    min-height: 260px;
}

.hero-left {
    background: #f6f6f6;
    padding: 2.2rem 3rem;
    display: flex;
    align-items: center;
    justify-content: center;
}

.hero-object {
    width: 260px;
    height: 260px;
    border-radius: 50%;
    background: radial-gradient(circle at 30% 20%, #ffffff 0, #f2f2f2 38%, #e1e1e1 65%, #f7f7f7 100%);
    box-shadow: 0 25px 40px rgba(0, 0, 0, 0.07), inset 0 0 0 1px rgba(255, 255, 255, 0.9);
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
}

.hero-object-inner {
    width: 150px;
    height: 150px;
    border-radius: 50%;
    border: 1px solid #d6d6d6;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.8rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #555555;
}

.hero-right {
    padding: 2.4rem 3rem;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.hero-kicker {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.3em;
    color: #a0a0a0;
    margin-bottom: 0.45rem;
}

.hero-title {
    font-size: 1.6rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    font-weight: 500;
    color: #111111;
    margin: 0 0 0.6rem 0;
}

.hero-subtitle {
    font-size: 0.92rem;
    color: #444444;
    max-width: 25rem;
    line-height: 1.6;
}

.hero-meta {
    margin-top: 1.1rem;
    font-size: 0.8rem;
    color: #777777;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

/* Inner content */
.frame-inner {
    padding: 1.8rem 2.3rem 2.1rem 2.3rem;
}

.section-label {
    font-size: 0.76rem;
    letter-spacing: 0.24em;
    text-transform: uppercase;
    color: #999999;
    margin-bottom: 0.1rem;
}

.section-title {
    font-size: 1.1rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    font-weight: 500;
    color: #111111;
    margin-bottom: 0.9rem;
}

.metric-card {
    border-radius: 16px;
    padding: 1rem 1rem;
    border: 1px solid #e5e5e5;
    background: #fdfdfd;
    text-align: left;
}

.metric-label {
    font-size: 0.72rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #999999;
    margin-bottom: 0.25rem;
}

.metric-value {
    font-size: 1.4rem;
    font-weight: 500;
    color: #111111;
}

/* Buttons */
.stButton > button {
    border-radius: 999px;
    border: 1px solid #111111;
    background: #111111;
    color: #ffffff;
    font-weight: 500;
    font-size: 0.78rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    padding: 0.55rem 1.5rem;
}

.stButton > button:hover {
    border-color: #000000;
    background: #000000;
    color: #ffffff;
}

/* Tables */
.stDataFrame,
.stTable {
    border-radius: 16px;
    border: 1px solid #e4e4e4;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.05);
    overflow: hidden;
}

/* Doctor cards */
.doctor-card {
    border-radius: 16px;
    border: 1px solid #e5e5e5;
    background: #fcfcfc;
    padding: 1rem 1.1rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 12px 30px rgba(0,0,0,0.04);
}

.doctor-card-title {
    font-size: 0.98rem;
    font-weight: 500;
    letter-spacing: 0.02em;
}

.doctor-card-sub {
    font-size: 0.82rem;
    color: #555555;
    margin-top: 0.15rem;
}

.doctor-card-meta {
    font-size: 0.75rem;
    color: #777777;
    margin-top: 0.35rem;
    text-transform: uppercase;
    letter-spacing: 0.16em;
}

.pill {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    border: 1px solid #e0e0e0;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    margin-right: 0.25rem;
    margin-top: 0.25rem;
}

/* Footer */
.custom-footer {
    text-align: center;
    padding: 1.8rem 0 0.4rem 0;
    font-size: 0.76rem;
    color: #777777;
    margin-top: 2rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------
# Sidebar header
# -----------------------------
st.sidebar.markdown(
    """
<div class="sidebar-brand">
    <div class="sidebar-logo">EMR</div>
    <div class="sidebar-subtitle">Clinical Configurator</div>
</div>
""",
    unsafe_allow_html=True,
)

# -----------------------------
# Database connection (demo values)
# -----------------------------
try:
    connection = mysql.connector.connect(
        host="db-mysql-itom-do-user-28250611-0.j.db.ondigitalocean.com",
        port=25060,
        user="4992_fra",
        password="Pass2025_4992",
        database="4992_fra",
    )
    db_connected = True

    st.sidebar.markdown(
        """
        <div class="sidebar-status">
            <span class="sidebar-status-dot"></span>
            <span>Database connected</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
except Error as e:
    db_connected = False
    connection = None

    st.sidebar.markdown(
        """
        <div class="sidebar-status">
            <span class="sidebar-status-dot" style="background:#dc2626;"></span>
            <span>Database offline</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(f"❌ Error connecting to MySQL Database: {e}")
    st.stop()

# -----------------------------
# Helper: run a query safely (SELECT)
# -----------------------------
def run_query(query, params=None):
    if not db_connected or not connection or not connection.is_connected():
        st.error("No active database connection.")
        return pd.DataFrame()

    try:
        df = pd.read_sql(query, connection, params=params)
        return df
    except Exception as e:
        st.error(f"Query error: {e}")
        return pd.DataFrame()


# -----------------------------
# Helper: run write queries (INSERT/UPDATE/DELETE)
# -----------------------------
def run_write(query, params=None):
    """
    Execute a write query (INSERT, UPDATE, DELETE) with optional params.
    """
    if not db_connected or not connection or not connection.is_connected():
        st.error("No active database connection.")
        return False

    try:
        cursor = connection.cursor()
        cursor.execute(query, params or [])
        connection.commit()
        cursor.close()
        return True
    except Exception as e:
        st.error(f"Write error: {e}")
        return False


# -----------------------------
# Helper: get next appointment_id (for non-AUTO_INCREMENT PK)
# -----------------------------
def get_next_appointment_id():
    """
    Compute the next appointment_id for inserts when the column
    is NOT auto-increment. Demo-safe: max(existing) + 1, or 1 if table is empty.
    """
    df = run_query("SELECT COALESCE(MAX(appointment_id) + 1, 1) AS next_id FROM appointments;")
    if df is not None and not df.empty:
        return int(df["next_id"][0])
    return 1


# -----------------------------
# IBCS-style color helper for Plotly charts
# -----------------------------
IBCS_GREEN = "rgb(0,176,80)"  # max
IBCS_RED = "rgb(192,0,0)"     # min
IBCS_GRAY = "rgb(217,217,217)"  # others


def ibcs_highlight_colors(values):
    if values is None:
        return []

    values = list(values)
    if len(values) == 0:
        return []

    max_v = max(values)
    min_v = min(values)

    if max_v == min_v:
        return [IBCS_GRAY] * len(values)

    colors = []
    for v in values:
        if v == max_v:
            colors.append(IBCS_GREEN)
        elif v == min_v:
            colors.append(IBCS_RED)
        else:
            colors.append(IBCS_GRAY)
    return colors


# -----------------------------
# Sidebar navigation
# -----------------------------
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "🧑‍🤝‍🧑 Patients",
        "🩻 Doctors",
        "📅 Appointments",
        "💊 Treatments",
        "💵 Billing",
        "🤖 Assistant",  # LLM data assistant
    ],
)

st.sidebar.markdown("---")

# -----------------------------
# Main frame container
# -----------------------------
st.markdown('<div class="frame">', unsafe_allow_html=True)

# Shared hero (top of frame)
st.markdown(
    """
<div class="hero">
    <div class="hero-left">
        <div class="hero-object">
            <div class="hero-object-inner">
                EMR · CORE
            </div>
        </div>
    </div>
    <div class="hero-right">
        <div class="hero-kicker">Electronic Medical Records</div>
        <h1 class="hero-title">Clinical data, calmly arranged.</h1>
        <p class="hero-subtitle">
            This console lets you browse the EMR schema as if it were a single object:
            patients, doctors, visits, treatments, and billing, explored in a quiet,
            minimal layout.
        </p>
        <div class="hero-meta">ITOM6265 · MySQL · Read-only interface</div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="frame-inner">', unsafe_allow_html=True)

# -----------------------------
# Overview page
# -----------------------------
if page == "🏠 Overview":
    st.markdown('<div class="section-label">Summary</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Overview of the record set</div>', unsafe_allow_html=True)

    # Prepare DataFrames for LLM context
    df_pat = pd.DataFrame()
    df_doc = pd.DataFrame()
    df_app = pd.DataFrame()
    reasons_df = pd.DataFrame()
    doctors_df = pd.DataFrame()
    recurrent_df = pd.DataFrame()
    apps_month_df = pd.DataFrame()

    # Top metrics
    c1, c2, c3 = st.columns(3)

    with c1:
        df_pat = run_query("SELECT COUNT(*) AS n FROM patients;")
        if not df_pat.empty:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Patients</div>
                    <div class="metric-value">{int(df_pat['n'][0]):,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c2:
        df_doc = run_query("SELECT COUNT(*) AS n FROM doctors;")
        if not df_doc.empty:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Doctors</div>
                    <div class="metric-value">{int(df_doc['n'][0]):,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c3:
        df_app = run_query("SELECT COUNT(*) AS n FROM appointments;")
        if not df_app.empty:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Appointments</div>
                    <div class="metric-value">{int(df_app['n'][0]):,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.markdown("**Visual summary**")

    # Charts row 1
    col_left, col_right = st.columns(2)

    with col_left:
        reasons_df = run_query(
            """
            SELECT reason_for_visit, COUNT(*) AS count
            FROM appointments
            GROUP BY reason_for_visit
            ORDER BY count DESC;
            """
        )

        if not reasons_df.empty:
            colors = ibcs_highlight_colors(reasons_df["count"].tolist())
            fig_reasons = px.pie(
                reasons_df,
                values="count",
                names="reason_for_visit",
                hole=0.6,
            )
            fig_reasons.update_traces(
                textposition="inside",
                textinfo="percent+label",
                marker=dict(
                    colors=colors,
                    line=dict(color="white", width=1),
                ),
            )
            fig_reasons.update_layout(
                title="Reasons for visit",
                showlegend=False,
                margin=dict(t=40, b=10, l=10, r=10),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_reasons, use_container_width=True)
        else:
            st.info("No appointment data available for reasons for visit.")

    with col_right:
        doctors_df = run_query(
            """
            SELECT CONCAT(d.first_name, ' ', d.last_name) AS doctor_name,
                   COUNT(*) AS count
            FROM appointments a
            JOIN doctors d ON a.doctor_id = d.doctor_id
            GROUP BY d.doctor_id, doctor_name
            ORDER BY count DESC
            LIMIT 10;
            """
        )

        if not doctors_df.empty:
            colors = ibcs_highlight_colors(doctors_df["count"].tolist())
            fig_docs = px.bar(
                doctors_df,
                x="count",
                y="doctor_name",
                orientation="h",
            )
            fig_docs.update_traces(
                marker=dict(
                    color=colors,
                    line=dict(color="rgb(200,200,200)", width=0.5),
                )
            )
            fig_docs.update_layout(
                title="Doctors with most appointments",
                yaxis_title="",
                xaxis_title="Appointments",
                margin=dict(t=40, b=10, l=10, r=10),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            fig_docs.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_docs, use_container_width=True)
        else:
            st.info("No appointment data available for doctors.")

    # Recurrent patients
    st.markdown("")

    recurrent_df = run_query(
        """
        SELECT CONCAT(p.first_name, ' ', p.last_name) AS patient_name,
               COUNT(*) AS count
        FROM appointments a
        JOIN patients p ON a.patient_id = p.patient_id
        GROUP BY p.patient_id, patient_name
        HAVING COUNT(*) >= 2
        ORDER BY count DESC
        LIMIT 10;
        """
    )

    if not recurrent_df.empty:
        colors = ibcs_highlight_colors(recurrent_df["count"].tolist())
        fig_pat = px.bar(
            recurrent_df,
            x="count",
            y="patient_name",
            orientation="h",
        )
        fig_pat.update_traces(
            marker=dict(
                color=colors,
                line=dict(color="rgb(200,200,200)", width=0.5),
            )
        )
        fig_pat.update_layout(
            title="Recurrent patients (2+ appointments)",
            yaxis_title="",
            xaxis_title="Appointments",
            margin=dict(t=40, b=10, l=10, r=10),
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        fig_pat.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_pat, use_container_width=True)
    else:
        st.info("No recurrent patients (2+ appointments) found in the data.")

    # Appointments per month
    st.markdown("")

    apps_month_df = run_query(
        """
        SELECT DATE_FORMAT(appointment_date, '%Y-%m-01') AS month,
               COUNT(*) AS count
        FROM appointments
        GROUP BY month
        ORDER BY month;
        """
    )

    if not apps_month_df.empty:
        apps_month_df["month"] = pd.to_datetime(apps_month_df["month"])
        colors = ibcs_highlight_colors(apps_month_df["count"].tolist())
        fig_apps_month = px.bar(
            apps_month_df,
            x="month",
            y="count",
        )
        fig_apps_month.update_traces(
            marker=dict(
                color=colors,
                line=dict(color="rgb(200,200,200)", width=0.5),
            )
        )
        fig_apps_month.update_layout(
            title="Appointments per month",
            xaxis_title="Month",
            yaxis_title="Appointments",
            margin=dict(t=40, b=10, l=10, r=10),
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig_apps_month, use_container_width=True)
    else:
        st.info("No appointment time series data available.")

    # Recent appointments table
    st.markdown("")
    st.caption("Recent appointments joined with patient and doctor names.")

    recent_apps = run_query(
        """
        SELECT a.appointment_id,
               p.first_name AS patient_first_name,
               p.last_name AS patient_last_name,
               d.first_name AS doctor_first_name,
               d.last_name AS doctor_last_name,
               a.appointment_date,
               a.appointment_time,
               a.reason_for_visit,
               a.status
        FROM appointments a
        JOIN patients p ON a.patient_id = p.patient_id
        JOIN doctors d ON a.doctor_id = d.doctor_id
        ORDER BY a.appointment_date DESC, a.appointment_time DESC
        LIMIT 50;
        """
    )

    if not recent_apps.empty:
        st.dataframe(recent_apps, use_container_width=True)
    else:
        st.info("No appointment data available.")

    # AI overview narrative
    st.markdown("")
    with st.expander("🤖 AI narrative for this overview"):
        st.caption(
            "Generate a concise, neutral summary of the main patterns in this dashboard "
            "(counts, reasons for visit, recurrent patients, and appointment volume over time)."
        )
        if st.button("Generate AI summary of current overview", key="ai_overview_btn"):
            context_json = build_overview_context(
                df_pat=df_pat,
                df_doc=df_doc,
                df_app=df_app,
                reasons_df=reasons_df,
                doctors_df=doctors_df,
                recurrent_df=recurrent_df,
                apps_month_df=apps_month_df,
            )

            system_prompt = dedent("""
                You are a clinical operations analyst. You receive structured JSON with
                aggregated EMR dashboard metrics (counts, visit reasons, recurrent patients,
                and appointment volume by month). You write short, neutral summaries for
                hospital administrators. Avoid speculation; describe only what the data supports.
            """)

            user_prompt = (
                "Here is the JSON representation of the current EMR overview dashboard:\n\n"
                f"{context_json}\n\n"
                "Write 3–6 bullet points summarizing key patterns and trends. Be concise, "
                "use plain language, and do not include the raw JSON again."
            )

            with st.spinner("Calling LLM to summarize overview..."):
                narrative = call_llm(system_prompt, user_prompt, temperature=0.2)

            st.markdown("### AI-generated overview")
            st.markdown(narrative)

# -----------------------------
# Patients page
# -----------------------------
elif page == "🧑‍🤝‍🧑 Patients":
    st.markdown('<div class="section-label">Entity</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Patients</div>', unsafe_allow_html=True)

    # Filters row 1
    col1, col2, col3 = st.columns([1.6, 1, 1])

    with col1:
        name = st.text_input("Search by first or last name")

    with col2:
        min_age = st.number_input("Min age", 0, 120, 0)
        max_age = st.number_input("Max age", 0, 120, 120)

    with col3:
        gender = st.selectbox(
            "Gender",
            options=["(All)", "Male", "Female", "Other"],
            index=0,
        )

    # Filters row 2
    col4, col5 = st.columns(2)

    with col4:
        insurance_filter = st.text_input("Filter by insurance provider")

    with col5:
        only_with_insurance = st.checkbox(
            "Only patients with insurance",
            value=False,
        )

    # Advanced filters
    with st.expander("Advanced filters · registration date"):
        use_reg_filter = st.checkbox(
            "Filter by registration date range",
            value=False,
        )
        reg_start, reg_end = None, None

        if use_reg_filter:
            default_start = pd.to_datetime("2015-01-01")
            default_end = pd.Timestamp.today().normalize()

            col_r1, col_r2 = st.columns(2)
            with col_r1:
                reg_start = st.date_input("Registered from", value=default_start)
            with col_r2:
                reg_end = st.date_input("Registered until", value=default_end)

    # Build query
    query = """
        SELECT
            patient_id,
            first_name,
            last_name,
            gender,
            date_of_birth,
            contact_number,
            address,
            registration_date,
            insurance_provider,
            insurance_number,
            email,
            TIMESTAMPDIFF(YEAR, date_of_birth, CURDATE()) AS age
        FROM patients
        WHERE 1=1
    """
    params = []

    if name:
        query += " AND (first_name LIKE %s OR last_name LIKE %s)"
        like = f"%{name}%"
        params.extend([like, like])

    query += " AND TIMESTAMPDIFF(YEAR, date_of_birth, CURDATE()) BETWEEN %s AND %s"
    params.extend([min_age, max_age])

    if gender != "(All)":
        query += " AND gender = %s"
        params.append(gender)

    if insurance_filter:
        query += " AND insurance_provider LIKE %s"
        params.append(f"%{insurance_filter}%")

    if only_with_insurance:
        query += " AND insurance_provider IS NOT NULL AND insurance_provider <> ''"

    if use_reg_filter and reg_start and reg_end:
        query += " AND registration_date BETWEEN %s AND %s"
        params.extend([reg_start, reg_end])

    df = run_query(query, params=params)

    if not df.empty:
        # Summary KPIs
        st.markdown("")
        st.markdown("**Summary for current filter**")

        k1, k2, k3 = st.columns(3)

        with k1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Patients</div>
                    <div class="metric-value">{len(df):,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with k2:
            avg_age = df["age"].mean()
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Average age</div>
                    <div class="metric-value">{avg_age:.1f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with k3:
            n_ins = df["insurance_provider"].notna().sum()
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">With insurance</div>
                    <div class="metric-value">{n_ins:,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Age distribution
        st.markdown("")
        st.markdown("**Age distribution**")

        ages = df["age"].dropna().astype(int)
        if not ages.empty:
            counts, bin_edges = np.histogram(ages, bins=15)
            bin_midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2
            hist_df = pd.DataFrame({"age_bin": bin_midpoints, "count": counts})

            colors = ibcs_highlight_colors(hist_df["count"].tolist())
            fig_age = px.bar(hist_df, x="age_bin", y="count")
            fig_age.update_traces(
                marker=dict(
                    color=colors,
                    line=dict(color="rgb(200,200,200)", width=0.5),
                )
            )
            fig_age.update_layout(
                title="Patients by age (histogram)",
                xaxis_title="Age (bin midpoint)",
                yaxis_title="Patients",
                margin=dict(t=40, b=10, l=10, r=10),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            st.plotly_chart(fig_age, use_container_width=True)
        else:
            st.info("No age data available for histogram.")

        # Table + download
        st.markdown("")
        st.markdown("**Patient records**")

        all_columns = list(df.columns)
        default_cols = [
            "patient_id",
            "first_name",
            "last_name",
            "age",
            "gender",
            "insurance_provider",
            "registration_date",
        ]
        default_cols = [c for c in default_cols if c in all_columns]

        selected_cols = st.multiselect(
            "Columns to display",
            options=all_columns,
            default=default_cols,
        )

        st.dataframe(df[selected_cols], use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download patients as CSV",
            data=csv,
            file_name="patients_export.csv",
            mime="text/csv",
        )

        # LLM: patient-level clinical summary
        st.markdown("")
        with st.expander("🤖 AI clinical summary for a specific patient"):
            st.caption(
                "Select a patient and generate a concise narrative summary based on "
                "their appointments, treatments, and billing history. "
                "(Demo only – not a clinical decision support tool.)"
            )

            patient_ids = df["patient_id"].tolist()
            if patient_ids:
                selected_patient_id = st.selectbox(
                    "Select patient ID",
                    options=patient_ids,
                    format_func=lambda pid: f"{pid} – {df.loc[df['patient_id']==pid, 'first_name'].iloc[0]} "
                                            f"{df.loc[df['patient_id']==pid, 'last_name'].iloc[0]}",
                )

                if st.button("Generate AI patient summary", key="ai_patient_summary"):
                    patient_row = df.loc[df["patient_id"] == selected_patient_id].iloc[0]

                    apps = run_query(
                        """
                        SELECT appointment_id, appointment_date, appointment_time,
                               reason_for_visit, status
                        FROM appointments
                        WHERE patient_id = %s
                        ORDER BY appointment_date DESC, appointment_time DESC
                        LIMIT 20;
                        """,
                        params=[selected_patient_id],
                    )

                    trts = run_query(
                        """
                        SELECT t.treatment_id, t.treatment_type, t.description,
                               t.cost, t.treatment_date
                        FROM treatments t
                        JOIN appointments a ON t.appointment_id = a.appointment_id
                        WHERE a.patient_id = %s
                        ORDER BY t.treatment_date DESC
                        LIMIT 20;
                        """,
                        params=[selected_patient_id],
                    )

                    bills = run_query(
                        """
                        SELECT bill_id, bill_date, amount, payment_method, payment_status
                        FROM billing
                        WHERE patient_id = %s
                        ORDER BY bill_date DESC
                        LIMIT 20;
                        """,
                        params=[selected_patient_id],
                    )

                    context = build_patient_context(
                        patient_row=patient_row,
                        appointments_df=apps,
                        treatments_df=trts,
                        billing_df=bills,
                    )

                    system_prompt = dedent("""
                        You are a clinical documentation assistant. You receive JSON describing:
                        - A single patient (demographics and registration info).
                        - Their recent appointments.
                        - Their recent treatments.
                        - Their recent billing entries.

                        Your task:
                        - Write a concise, neutral summary (1–2 short paragraphs + bullet list)
                          suitable for a clinician reading the chart.
                        - Focus on visit patterns, major treatments, and any notable billing patterns.
                        - Do not invent diagnoses or clinical details that are not present.
                        - Do not give medical advice or recommendations.
                    """)

                    user_prompt = (
                        "Here is the JSON for one patient and their recent activity:\n\n"
                        f"{context}\n\n"
                        "Write the summary now."
                    )

                    with st.spinner("Calling LLM to summarize patient..."):
                        summary = call_llm(system_prompt, user_prompt, temperature=0.2)

                    st.markdown("### AI-generated patient summary")
                    st.markdown(summary)
            else:
                st.info("No patients available for AI summary.")
    else:
        st.info("No patients match your filters.")

# -----------------------------
# Doctors page
# -----------------------------
elif page == "🩻 Doctors":
    st.markdown('<div class="section-label">Entity</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Doctors</div>', unsafe_allow_html=True)

    # Filters
    f1, f2 = st.columns([1.4, 1])

    with f1:
        search = st.text_input("Search by name or email")

    with f2:
        view_mode = st.radio(
            "Layout",
            options=["Table", "Cards"],
            index=0,
            horizontal=True,
        )

    f3, f4 = st.columns(2)

    with f3:
        spec = st.text_input("Filter by specialization (e.g., Pediatrics, Oncology)")

    with f4:
        branch = st.text_input("Filter by hospital branch")

    f5, _ = st.columns([1, 1])

    with f5:
        min_exp = st.number_input("Min years of experience", 0, 60, 0)

    # Build query
    query = """
        SELECT
            doctor_id,
            first_name,
            last_name,
            specialization,
            phone_number,
            years_experience,
            hospital_branch,
            email
        FROM doctors
        WHERE 1=1
    """
    params = []

    if search:
        query += " AND (CONCAT(first_name, ' ', last_name) LIKE %s OR email LIKE %s)"
        like = f"%{search}%"
        params.extend([like, like])

    if spec:
        query += " AND specialization LIKE %s"
        params.append(f"%{spec}%")

    if branch:
        query += " AND hospital_branch LIKE %s"
        params.append(f"%{branch}%")

    if min_exp > 0:
        query += " AND years_experience >= %s"
        params.append(min_exp)

    query += " ORDER BY last_name, first_name"
    docs = run_query(query, params=params)

    if not docs.empty:
        # Summary metrics
        st.markdown("")
        st.markdown("**Summary for current filter**")

        d1, d2, d3 = st.columns(3)

        with d1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Doctors</div>
                    <div class="metric-value">{len(docs):,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with d2:
            if "years_experience" in docs.columns:
                avg_exp = docs["years_experience"].dropna().mean()
            else:
                avg_exp = None

            val = f"{avg_exp:.1f}" if avg_exp is not None and not np.isnan(avg_exp) else "—"

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Avg experience (years)</div>
                    <div class="metric-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with d3:
            if "hospital_branch" in docs.columns:
                n_branches = docs["hospital_branch"].dropna().nunique()
            else:
                n_branches = 0

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Hospital branches</div>
                    <div class="metric-value">{n_branches}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")
        st.markdown("**Doctor directory**")

        # CSV download
        csv_docs = docs.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download doctors as CSV",
            data=csv_docs,
            file_name="doctors_export.csv",
            mime="text/csv",
        )

        st.markdown("")

        if view_mode == "Table":
            st.dataframe(docs, use_container_width=True)
        else:
            max_cards = 24
            docs_cards = docs.fillna("")

            if len(docs_cards) > max_cards:
                st.caption(
                    f"Showing first {max_cards} doctors as cards "
                    f"(total {len(docs_cards):,})."
                )
            else:
                st.caption(f"Showing {len(docs_cards):,} doctors as cards.")

            cols = st.columns(3)
            for idx, row in enumerate(docs_cards.itertuples(index=False)):
                if idx >= max_cards:
                    break

                col = cols[idx % 3]
                with col:
                    full_name = f"{row.first_name} {row.last_name}".strip()
                    specialization = row.specialization or "—"
                    branch_val = row.hospital_branch or "—"
                    years_exp = row.years_experience if row.years_experience != "" else "—"
                    phone = row.phone_number or "—"
                    email = row.email or "—"

                    card_html = f"""
                        <div class="doctor-card">
                            <div class="doctor-card-title">{full_name}</div>
                            <div class="doctor-card-sub">
                                {specialization} · {branch_val}
                            </div>
                            <div class="doctor-card-meta">
                                <span class="pill">
                                    {years_exp if years_exp == "—" else str(years_exp) + " yrs"}
                                </span>
                                <span class="pill">ID {row.doctor_id}</span>
                            </div>
                            <div style="margin-top:0.55rem;font-size:0.78rem;color:#555555;">
                                {phone}<br/>
                                <a href="mailto:{email}" style="color:#111111;text-decoration:none;">
                                    {email}
                                </a>
                            </div>
                        </div>
                    """
                    st.markdown(card_html, unsafe_allow_html=True)
    else:
        st.info("No doctors match your filters.")

# -----------------------------
# Appointments page
# -----------------------------
elif page == "📅 Appointments":
    st.markdown('<div class="section-label">Flow</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Appointments</div>', unsafe_allow_html=True)

    # Status distribution chart
    st.markdown("**Status distribution**")

    apps_status_df = run_query(
        """
        SELECT status, COUNT(*) AS count
        FROM appointments
        GROUP BY status
        ORDER BY count DESC;
        """
    )

    if not apps_status_df.empty:
        colors = ibcs_highlight_colors(apps_status_df["count"].tolist())
        fig_status = px.bar(apps_status_df, x="status", y="count")
        fig_status.update_traces(
            marker=dict(
                color=colors,
                line=dict(color="rgb(200,200,200)", width=0.5),
            )
        )
        fig_status.update_layout(
            title="Appointments by status",
            xaxis_title="Status",
            yaxis_title="Appointments",
            margin=dict(t=40, b=10, l=10, r=10),
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig_status, use_container_width=True)
    else:
        st.info("No appointment status data available.")

    st.markdown("---")

    # Create new appointment
    st.markdown("### Create new appointment")

    with st.expander("➕ New appointment"):
        patients_df = run_query(
            "SELECT patient_id, first_name, last_name FROM patients ORDER BY last_name, first_name;"
        )
        doctors_df = run_query(
            "SELECT doctor_id, first_name, last_name FROM doctors ORDER BY last_name, first_name;"
        )

        if patients_df.empty or doctors_df.empty:
            st.info("Need at least one patient and one doctor to create appointments.")
        else:
            selected_patient = st.selectbox(
                "Patient",
                options=patients_df["patient_id"],
                format_func=lambda pid: (
                    patients_df.loc[patients_df["patient_id"] == pid, "first_name"].iloc[0]
                    + " "
                    + patients_df.loc[patients_df["patient_id"] == pid, "last_name"].iloc[0]
                    + f" (ID {pid})"
                ),
            )

            selected_doctor = st.selectbox(
                "Doctor",
                options=doctors_df["doctor_id"],
                format_func=lambda did: (
                    doctors_df.loc[doctors_df["doctor_id"] == did, "first_name"].iloc[0]
                    + " "
                    + doctors_df.loc[doctors_df["doctor_id"] == did, "last_name"].iloc[0]
                    + f" (ID {did})"
                ),
            )

            col_date, col_time = st.columns(2)
            with col_date:
                new_date = st.date_input("Appointment date")
            with col_time:
                new_time = st.time_input("Appointment time")

            reason = st.text_input("Reason for visit")
            status_new = st.selectbox(
                "Status",
                options=["Scheduled", "Completed", "Cancelled"],
                index=0,
            )

            if st.button("Create appointment", type="primary"):
                if not reason.strip():
                    st.warning("Please enter a reason for visit.")
                else:
                    # Compute next appointment_id explicitly
                    next_id = get_next_appointment_id()

                    insert_sql = """
                        INSERT INTO appointments
                            (appointment_id, patient_id, doctor_id, appointment_date, appointment_time, reason_for_visit, status)
                        VALUES
                            (%s, %s, %s, %s, %s, %s, %s);
                    """
                    ok = run_write(
                        insert_sql,
                        params=[
                            next_id,
                            selected_patient,
                            selected_doctor,
                            new_date,
                            new_time,
                            reason.strip(),
                            status_new,
                        ],
                    )
                    if ok:
                        st.success(f"✅ Appointment created (ID {next_id}).")
                    else:
                        st.error("Could not create appointment.")

    st.markdown("---")

    # Filters for viewing/editing appointments
    col1, col2 = st.columns(2)

    with col1:
        patient_last = st.text_input("Filter by patient last name")

    with col2:
        status_filter = st.selectbox(
            "Status",
            options=["(All)", "Scheduled", "Completed", "Cancelled"],
            index=0,
        )

    query = """
        SELECT
            a.appointment_id,
            p.first_name AS patient_first_name,
            p.last_name AS patient_last_name,
            d.first_name AS doctor_first_name,
            d.last_name AS doctor_last_name,
            a.appointment_date,
            a.appointment_time,
            a.reason_for_visit,
            a.status
        FROM appointments a
        JOIN patients p ON a.patient_id = p.patient_id
        JOIN doctors d ON a.doctor_id = d.doctor_id
        WHERE 1=1
    """
    params = []

    if patient_last:
        query += " AND p.last_name LIKE %s"
        params.append(f"%{patient_last}%")

    if status_filter != "(All)":
        query += " AND a.status = %s"
        params.append(status_filter)

    query += " ORDER BY a.appointment_date DESC, a.appointment_time DESC"
    apps = run_query(query, params=params)

    if not apps.empty:
        st.markdown("### Appointments list")
        st.dataframe(apps, use_container_width=True)

        # Edit existing appointment
        st.markdown("### Edit existing appointment")

        selected_app_id = st.selectbox(
            "Select appointment to edit",
            options=apps["appointment_id"],
            format_func=lambda aid: (
                f"ID {aid} – "
                + apps.loc[apps["appointment_id"] == aid, "patient_last_name"].iloc[0]
                + ", "
                + apps.loc[apps["appointment_id"] == aid, "patient_first_name"].iloc[0]
                + " with Dr. "
                + apps.loc[apps["appointment_id"] == aid, "doctor_last_name"].iloc[0]
            ),
        )

        row = apps.loc[apps["appointment_id"] == selected_app_id].iloc[0]

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            new_date_edit = st.date_input("New date", value=row["appointment_date"])
        with col_d2:
            new_time_edit = st.time_input("New time", value=row["appointment_time"])

        allowed_statuses = ["Scheduled", "Completed", "Cancelled"]
        current_status = row["status"] if row["status"] in allowed_statuses else "Scheduled"

        new_status_edit = st.selectbox(
            "New status",
            options=allowed_statuses,
            index=allowed_statuses.index(current_status),
        )

        new_reason_edit = st.text_input(
            "Reason for visit",
            value=row["reason_for_visit"] or "",
        )

        if st.button("Save changes to appointment"):
            update_sql = """
                UPDATE appointments
                SET appointment_date = %s,
                    appointment_time = %s,
                    status = %s,
                    reason_for_visit = %s
                WHERE appointment_id = %s;
            """
            ok = run_write(
                update_sql,
                params=[
                    new_date_edit,
                    new_time_edit,
                    new_status_edit,
                    new_reason_edit.strip(),
                    int(selected_app_id),
                ],
            )
            if ok:
                st.success("✅ Appointment updated.")
            else:
                st.error("Could not update appointment.")
    else:
        st.info("No appointments match your filters.")

# -----------------------------
# Treatments page
# -----------------------------
elif page == "💊 Treatments":
    st.markdown('<div class="section-label">Flow</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Treatments</div>', unsafe_allow_html=True)

    st.markdown("**Cost profile**")

    trt_cost_df = run_query(
        """
        SELECT treatment_type, AVG(cost) AS avg_cost
        FROM treatments
        GROUP BY treatment_type
        HAVING COUNT(*) >= 1
        ORDER BY avg_cost DESC
        LIMIT 15;
        """
    )

    if not trt_cost_df.empty:
        colors = ibcs_highlight_colors(trt_cost_df["avg_cost"].tolist())
        fig_trt_cost = px.bar(
            trt_cost_df,
            x="avg_cost",
            y="treatment_type",
            orientation="h",
        )
        fig_trt_cost.update_traces(
            marker=dict(
                color=colors,
                line=dict(color="rgb(200,200,200)", width=0.5),
            )
        )
        fig_trt_cost.update_layout(
            title="Top 15 treatment types by average cost",
            xaxis_title="Average cost",
            yaxis_title="Treatment type",
            margin=dict(t=40, b=10, l=10, r=10),
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        fig_trt_cost.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_trt_cost, use_container_width=True)
    else:
        st.info("No treatment cost data available.")

    st.markdown("---")

    ttype = st.text_input("Filter by treatment type (e.g., Chemotherapy, MRI)")

    query = """
        SELECT
            t.treatment_id,
            t.treatment_type,
            t.description,
            t.cost,
            t.treatment_date,
            a.appointment_id,
            p.first_name AS patient_first_name,
            p.last_name AS patient_last_name
        FROM treatments t
        JOIN appointments a ON t.appointment_id = a.appointment_id
        JOIN patients p ON a.patient_id = p.patient_id
        WHERE 1=1
    """
    params = []

    if ttype:
        query += " AND t.treatment_type LIKE %s"
        params.append(f"%{ttype}%")

    query += " ORDER BY t.treatment_date DESC"
    trt = run_query(query, params=params)

    if not trt.empty:
        st.dataframe(trt, use_container_width=True)
    else:
        st.info("No treatments match your filters.")

# -----------------------------
# Billing page
# -----------------------------
elif page == "💵 Billing":
    st.markdown('<div class="section-label">Flow</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Billing</div>', unsafe_allow_html=True)

    st.markdown("**Payment status distribution**")

    bill_status_df = run_query(
        """
        SELECT payment_status, COUNT(*) AS count
        FROM billing
        GROUP BY payment_status
        ORDER BY count DESC;
        """
    )

    if not bill_status_df.empty:
        colors = ibcs_highlight_colors(bill_status_df["count"].tolist())
        fig_bill_status = px.bar(
            bill_status_df,
            x="payment_status",
            y="count",
        )
        fig_bill_status.update_traces(
            marker=dict(
                color=colors,
                line=dict(color="rgb(200,200,200)", width=0.5),
            )
        )
        fig_bill_status.update_layout(
            title="Bills by payment status",
            xaxis_title="Payment status",
            yaxis_title="Bills",
            margin=dict(t=40, b=10, l=10, r=10),
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig_bill_status, use_container_width=True)
    else:
        st.info("No billing status data available.")

    st.markdown("")

    bill_month_df = run_query(
        """
        SELECT DATE_FORMAT(bill_date, '%Y-%m-01') AS month,
               SUM(amount) AS revenue
        FROM billing
        GROUP BY month
        ORDER BY month;
        """
    )

    if not bill_month_df.empty:
        bill_month_df["month"] = pd.to_datetime(bill_month_df["month"])
        colors = ibcs_highlight_colors(bill_month_df["revenue"].tolist())
        fig_bill_month = px.bar(
            bill_month_df,
            x="month",
            y="revenue",
        )
        fig_bill_month.update_traces(
            marker=dict(
                color=colors,
                line=dict(color="rgb(200,200,200)", width=0.5),
            )
        )
        fig_bill_month.update_layout(
            title="Monthly revenue",
            xaxis_title="Month",
            yaxis_title="Revenue",
            margin=dict(t=40, b=10, l=10, r=10),
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig_bill_month, use_container_width=True)
    else:
        st.info("No revenue time series data available.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        method = st.text_input(
            "Filter by payment method (e.g., Insurance, Credit Card)",
        )

    with col2:
        status_b = st.selectbox(
            "Payment status",
            options=["(All)", "Paid", "Pending", "Rejected"],
            index=0,
        )

    query = """
        SELECT
            b.bill_id,
            b.bill_date,
            b.amount,
            b.payment_method,
            b.payment_status,
            p.first_name AS patient_first_name,
            p.last_name AS patient_last_name,
            t.treatment_type
        FROM billing b
        JOIN patients p ON b.patient_id = p.patient_id
        JOIN treatments t ON b.treatment_id = t.treatment_id
        WHERE 1=1
    """
    params = []

    if method:
        query += " AND b.payment_method LIKE %s"
        params.append(f"%{method}%")

    if status_b != "(All)":
        query += " AND b.payment_status = %s"
        params.append(status_b)

    query += " ORDER BY b.bill_date DESC"
    bills = run_query(query, params=params)

    if not bills.empty:
        st.dataframe(bills, use_container_width=True)
    else:
        st.info("No billing records match your filters.")

# -----------------------------
# 🤖 Assistant page (LLM + SQL)
# -----------------------------
elif page == "🤖 Assistant":
    st.markdown('<div class="section-label">Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Ask the EMR</div>', unsafe_allow_html=True)

    st.write(
        "Ask natural-language questions about patients, appointments, treatments, or billing. "
        "The assistant will generate a safe, read-only SQL query, run it, and summarize the result."
    )

    question = st.text_area(
        "Your question",
        placeholder="Examples:\n"
                    "- How many appointments were completed last month?\n"
                    "- Which treatment types are most common?\n"
                    "- List the top 10 patients by number of appointments.",
        height=120,
    )

    if st.button("Run EMR assistant", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Generating SQL from your question..."):
                sql = generate_sql_from_question(question)

            # If LLM or safety returned an error, surface it directly
            if isinstance(sql, str) and (sql.startswith("ERROR:") or sql.startswith("⚠️")):
                st.error(sql)
            else:
                st.markdown("**Generated SQL (read-only)**")
                st.code(sql, language="sql")

                with st.spinner("Running query..."):
                    df_res = run_query(sql)

                if df_res is None or df_res.empty:
                    st.info("Query returned no rows.")
                else:
                    st.markdown("**Query results (preview)**")
                    st.dataframe(df_res, use_container_width=True)

                    st.markdown("**AI explanation**")
                    with st.spinner("Summarizing results..."):
                        explanation = summarize_query_results(question, sql, df_res)

                    st.markdown(explanation)

# -----------------------------
# Close frame + footer
# -----------------------------
st.markdown("</div></div>", unsafe_allow_html=True)

st.markdown(
    """
<div class="custom-footer">
    <p>EMR Configurator · ITOM6265</p>
    <p>Streamlit · MySQL · LLM-augmented interface for clinical data (demo only).</p>
</div>
""",
    unsafe_allow_html=True,
)

if connection and connection.is_connected():
    connection.close()
