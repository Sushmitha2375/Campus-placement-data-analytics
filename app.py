
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import core as c

from workflow import workflow
from home import show_home


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Campus Placement AI",
    page_icon="🎓",
    layout="wide"
)


# SIDEBAR NAVIGATION

pages = [
    "Home",
    "Dashboard",
    "Daily upload",
    "Student records",
    "Placement analytics",
    "Salary analytics",
    "Prediction",
    "AI assistant",
    "Model performance",
    "Agent activity",
    "Reports"
]

if "navigation" not in st.session_state:
    st.session_state.navigation = "Home"

if st.session_state.pop("go_to_dashboard", False):
    st.session_state.navigation = "Dashboard"

with st.sidebar:

    st.title("🎓 Campus Placement AI")

    st.caption("Intelligent Recruitment Analytics")

    st.divider()

    page = st.radio(
        "Navigation",
        pages,
        key="navigation"
    )

    st.divider()

    st.caption("Powered by Agentic AI, ML and SQL")


# WELCOME PAGE

if page == "Home":

    if show_home():
        st.session_state.go_to_dashboard = True
        st.rerun()

    st.stop()


# APPLICATION HEADER

st.title("Campus Placement AI")

st.caption(
    "SQL analytics · Placement prediction · "
    "Local LLM · Automated LangGraph workflow"
)


# INITIAL DATABASE SETUP

if c.read().empty:

    with st.spinner(
        "First run: validating historical data "
        "and training models..."
    ):

        workflow.invoke({
            "raw": pd.read_csv(
                c.ROOT / "data/initial.csv",
                dtype={"student_id": str}
            )
        })

d = c.read()


# DASHBOARD

if page == "Dashboard":

    st.header("Placement Overview")

    s = c.summary(d)

    cols = st.columns(5)

    for col, (k, v) in zip(cols, list(s.items())[:5]):

        col.metric(
            k.replace("_", " ").title(),
            str(v) + ("%" if k == "placement_rate" else "")
        )

    st.caption("Placement rate excludes pending outcomes.")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            names=["Placed", "Not placed", "Pending"],
            values=[
                s["placed"],
                s["unplaced"],
                s["pending"]
            ],
            hole=0.55,
            title="Placement Status Distribution",
            color_discrete_sequence=[
                "#0D9488",
                "#EF4444",
                "#F59E0B"
            ]
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            c.grouped(d, "branch"),
            x="branch",
            y="placement_rate",
            hover_data=["known_students"],
            title="Branch-wise Placement Rate",
            color_discrete_sequence=["#2563EB"]
        )

        st.plotly_chart(fig, use_container_width=True)

    hist = c.table("snapshots")

    if not hist.empty:

        st.plotly_chart(
            px.line(
                hist,
                x="time",
                y=["total", "placed", "unplaced", "pending"],
                markers=True,
                title="Student Data Upload History"
            ),
            use_container_width=True
        )

    st.caption(
        "Upload history represents database updates, "
        "not historical placement dates."
    )


# DAILY UPLOAD

elif page == "Daily upload":

    from io import BytesIO

    st.header("Student Data Management")

    st.info(
        "New IDs need all 15 prediction features. "
        "Existing IDs can update only changed fields. "
        "Blank cells preserve old values. "
        "Choose Pending explicitly for unknown outcomes."
    )

    st.caption(
        "Initial dataset names are fictional demonstration "
        "names. Use authorized student data only."
    )

    def process(raw):

        try:

            with st.spinner(
                "Agents validating, updating SQL, "
                "predicting and generating reports..."
            ):

                result = workflow.invoke({
                    "raw": raw.reset_index(drop=True)
                })

            st.write(
                f"Accepted: {len(result['rows'])}; "
                f"Rejected: {len(result['errors'])}"
            )

            if result["rows"]:

                st.success(
                    result.get("message", "Records processed.")
                )

            if result["errors"]:

                e = pd.DataFrame(result["errors"])

                st.dataframe(e)

                st.download_button(
                    "Download rejected rows",
                    e.to_csv(index=False),
                    "errors.csv"
                )

            summary = c.summary(c.read())

            st.subheader("Updated Placement Summary")

            cols = st.columns(5)

            for col, (k, v) in zip(
                cols,
                list(summary.items())[:5]
            ):

                col.metric(
                    k.replace("_", " ").title(),
                    str(v) + (
                        "%" if k == "placement_rate" else ""
                    )
                )

        except Exception as e:

            c.log("Entry failure", str(e))
            st.error(str(e))

    template = pd.DataFrame(columns=c.COLS)

    buf = BytesIO()

    template.to_excel(buf, index=False)

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "Download Excel template",
            buf.getvalue(),
            "upload_template.xlsx"
        )

    with col2:

        st.download_button(
            "Download CSV template",
            template.to_csv(index=False),
            "upload_template.csv"
        )

    mode = st.radio(
        "Entry method",
        [
            "Single student form",
            "Excel-style table",
            "CSV / Excel file"
        ],
        horizontal=True
    )

    # SINGLE STUDENT FORM

    if mode == "Single student form":

        sid = st.text_input(
            "Student ID (new or existing)"
        ).strip()

        old = d[d.student_id == sid]

        prior = old.iloc[0].to_dict() if len(old) else {}

        st.caption(
            "Updating existing student"
            if prior else
            "Adding new student"
        )

        with st.form("entry_" + sid):

            vals = {"student_id": sid}

            cols = st.columns(3)

            fields = (
                ["student_name"]
                + c.FEATURES
                + [
                    "placed",
                    "company_type",
                    "job_role",
                    "salary_lpa"
                ]
            )

            for i, k in enumerate(fields):

                with cols[i % 3]:

                    v = prior.get(k)

                    v = None if pd.isna(v) else v

                    label = k.replace("_", " ").title()

                    if k == "placed":

                        opts = [
                            "Pending",
                            "Placed",
                            "Not Placed"
                        ]

                        vals[k] = st.selectbox(
                            "Actual placement status",
                            opts,
                            index=(
                                0 if v is None
                                else 1 if v == 1
                                else 2
                            )
                        )

                    elif k in c.NUM:

                        lo, hi = c.BOUNDS[k]

                        vals[k] = st.number_input(
                            label,
                            min_value=float(lo),
                            max_value=float(hi),
                            value=(
                                None if v is None else float(v)
                            ),
                            step=1.0 if k in c.INTS else 0.1
                        )

                    elif k == "salary_lpa":

                        vals[k] = st.number_input(
                            "Salary (LPA; only if placed)",
                            min_value=0.0,
                            value=(
                                None if v is None else float(v)
                            )
                        )

                    else:

                        vals[k] = st.text_input(
                            label,
                            value="" if v is None else str(v)
                        )

            if st.form_submit_button(
                "Save and process automatically"
            ):

                if not sid:

                    st.error("Please enter a student ID.")

                else:

                    if vals["placed"] != "Placed":

                        vals["salary_lpa"] = None

                    process(pd.DataFrame([vals]))

    # EXCEL-STYLE TABLE

    elif mode == "Excel-style table":

        st.caption(
            "Add rows with the + control. "
            "Enter existing IDs for partial updates. "
            "Leave unused cells blank."
        )

        grid = pd.DataFrame(
            [{k: None for k in c.COLS}],
            dtype=object
        )

        cfg = {
            k: st.column_config.TextColumn(k)
            for k in c.COLS
        }

        cfg["placed"] = st.column_config.SelectboxColumn(
            "Actual status",
            options=[
                "Pending",
                "Placed",
                "Not Placed"
            ]
        )

        edited = st.data_editor(
            grid,
            num_rows="dynamic",
            column_config=cfg,
            use_container_width=True,
            key="daily_grid"
        )

        if st.button("Save table and process automatically"):

            raw = edited.replace(
                r"^\s*$",
                None,
                regex=True
            ).dropna(how="all")

            if raw.empty:

                st.warning("Enter at least one row.")

            else:

                process(raw)

    # CSV OR EXCEL UPLOAD

    else:

        f = st.file_uploader(
            "Upload CSV or Excel",
            type=["csv", "xlsx"]
        )

        if f and st.button(
            "Process upload",
            type="primary"
        ):

            try:

                raw = (
                    pd.read_csv(f, dtype=str)
                    if f.name.lower().endswith(".csv")
                    else pd.read_excel(f, dtype=str)
                )

                process(raw)

            except Exception as e:

                st.error(str(e))


# STUDENT RECORDS

elif page == "Student records":

    st.header("Student Records")

    q = st.text_input(
        "Search by student ID or name"
    )

    filtered = d[
        d.student_id.astype(str).str.contains(
            q,
            case=False,
            regex=False
        )
        |
        d.student_name.fillna("").str.contains(
            q,
            case=False,
            regex=False
        )
    ]

    st.metric("Matching students", len(filtered))

    st.dataframe(
        filtered,
        use_container_width=True
    )


# PLACEMENT AND SALARY ANALYTICS

elif page in [
    "Placement analytics",
    "Salary analytics"
]:

    st.header(page.title())

    available_branches = sorted(
        d.branch.dropna().unique()
    )

    branches = st.multiselect(
        "Branches",
        available_branches,
        default=available_branches
    )

    r = st.slider(
        "CGPA range",
        0.0,
        10.0,
        (0.0, 10.0)
    )

    f = d[
        d.branch.isin(branches)
        & d.cgpa.between(*r)
    ]

    k = f[f.placed.notna()].copy()

    k["status"] = k.placed.map({
        0: "Not placed",
        1: "Placed"
    })

    # PLACEMENT ANALYTICS

    if page == "Placement analytics":

        fields = [
            "branch",
            "internships",
            "projects",
            "python_skill",
            "dsa_skill",
            "ml_skill",
            "web_dev_skill",
            "backlogs",
            "college_tier",
            "skill_score"
        ]

        for field in fields:

            st.plotly_chart(
                px.bar(
                    c.grouped(f, field),
                    x=field,
                    y="placement_rate",
                    hover_data=["known_students"],
                    title=(
                        field.replace("_", " ").title()
                        + " vs Placement Rate"
                    ),
                    color_discrete_sequence=["#2563EB"]
                ),
                use_container_width=True
            )

        fields = [
            "cgpa",
            "coding_score",
            "communication_score",
            "aptitude_score",
            "resume_score"
        ]

        for field in fields:

            st.plotly_chart(
                px.box(
                    k,
                    x="status",
                    y=field,
                    title=(
                        field.replace("_", " ").title()
                        + " by Actual Outcome"
                    ),
                    color="status"
                ),
                use_container_width=True
            )

        st.plotly_chart(
            px.imshow(
                k[c.NUM + ["placed"]].corr(),
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
                title="Correlation Analysis"
            ),
            use_container_width=True
        )

        st.caption(
            "Correlation indicates association, "
            "not causation."
        )

    # SALARY ANALYTICS

    else:

        st.warning(
            "Salary unit and dataset authenticity are "
            "not independently verified. Only positive "
            "salaries of placed students are included."
        )

        s = f[
            (f.placed == 1)
            & (f.salary_lpa > 0)
        ]

        if s.empty:

            st.info(
                "No salary records match the selected filters."
            )

        else:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Average recorded salary",
                f"{s.salary_lpa.mean():.2f} LPA"
            )

            col2.metric(
                "Highest recorded salary",
                f"{s.salary_lpa.max():.2f} LPA"
            )

            col3.metric(
                "Lowest recorded salary",
                f"{s.salary_lpa.min():.2f} LPA"
            )

            st.write(s.salary_lpa.describe())

            st.plotly_chart(
                px.histogram(
                    s,
                    x="salary_lpa",
                    title="Salary Distribution"
                ),
                use_container_width=True
            )

            st.plotly_chart(
                px.box(
                    s,
                    x="branch",
                    y="salary_lpa",
                    title="Branch-wise Salary Distribution"
                ),
                use_container_width=True
            )

            st.plotly_chart(
                px.scatter(
                    s,
                    x="cgpa",
                    y="salary_lpa",
                    color="branch",
                    title="CGPA vs Salary"
                ),
                use_container_width=True
            )

            st.dataframe(
                s.groupby("branch").salary_lpa.agg([
                    "count",
                    "mean",
                    "min",
                    "max"
                ])
            )


# PLACEMENT PREDICTION

elif page == "Prediction":

    st.header("Placement Prediction")

    st.caption(
        "Scores are model estimates, not guaranteed "
        "outcomes. Never use them to exclude students."
    )

    p = c.predictions(d)

    st.subheader("Pending Student Predictions")

    st.dataframe(p)

    st.download_button(
        "Download pending predictions",
        p.to_csv(index=False),
        "predictions.csv"
    )

    if c.MODEL.exists():

        st.subheader("Individual Student Prediction")

        with st.form("predict"):

            vals = {}

            cols = st.columns(3)

            for i, k in enumerate(c.FEATURES):

                with cols[i % 3]:

                    if k == "branch":

                        vals[k] = st.selectbox(
                            k,
                            sorted(d.branch.unique())
                        )

                    else:

                        lo, hi = c.BOUNDS[k]

                        v = float(d[k].median())

                        vals[k] = st.number_input(
                            k.replace("_", " ").title(),
                            float(lo),
                            float(hi),
                            float(
                                round(v)
                                if k in c.INTS
                                else v
                            ),
                            step=(
                                1.0 if k in c.INTS else 0.1
                            )
                        )

            if st.form_submit_button("Predict"):

                if any(vals[k] % 1 for k in c.INTS):

                    st.error(
                        "Integer fields must be whole numbers."
                    )

                else:

                    m = joblib.load(c.MODEL)["model"]

                    x = pd.DataFrame([vals])

                    score = m.predict_proba(x)[0, 1]

                    st.metric(
                        "Placement model score",
                        f"{score:.1%}"
                    )

                    st.progress(float(score))

                    if m.predict(x)[0]:

                        st.success("Likely placed")

                    else:

                        st.warning("Less likely placed")

    else:

        st.warning("No trained model available.")


# AI ASSISTANT

elif page == "AI assistant":

    from assistant import answer

    st.header("AI Placement Assistant")

    st.caption(
        "Powered by local Hugging Face Qwen. "
        "Restricted database tools only; "
        "no arbitrary SQL."
    )

    use = st.checkbox(
        "Use Hugging Face LLM",
        True
    )

    if "chat_history" not in st.session_state:

        st.session_state.chat_history = []

    if st.button("Clear conversation"):

        st.session_state.chat_history = []

        st.rerun()

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            if isinstance(
                message["content"],
                pd.DataFrame
            ):

                st.dataframe(
                    message["content"],
                    use_container_width=True
                )

            else:

                st.write(message["content"])

    q = st.chat_input(
        "Ask about students, placements, salaries or skills..."
    )

    if q:

        st.session_state.chat_history.append({
            "role": "user",
            "content": q
        })

        with st.chat_message("user"):

            st.write(q)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Analysing placement data..."
                ):

                    label, result = answer(q, use)

                if isinstance(result, pd.DataFrame):

                    st.dataframe(
                        result,
                        use_container_width=True
                    )

                else:

                    st.write(result)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result
                })

            except Exception as e:

                st.error(str(e))


# MODEL PERFORMANCE

elif page == "Model performance":

    st.header("Machine Learning Model Performance")

    if c.MODEL.exists():

        b = joblib.load(c.MODEL)

        st.success(
            f"Selected model: {b['winner']}"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Training records",
            b["train_count"]
        )

        col2.metric(
            "Holdout records",
            b["test_count"]
        )

        metrics = pd.DataFrame(
            b["metrics"]
        ).T.drop(
            columns="confusion",
            errors="ignore"
        )

        st.subheader("Model Comparison")

        st.dataframe(
            metrics,
            use_container_width=True
        )

        winner_metrics = b["metrics"][b["winner"]]

        st.subheader("Selected Model Metrics")

        available_metrics = [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1 Score"),
            ("f1_score", "F1 Score"),
            ("roc_auc", "ROC-AUC"),
            ("balanced_accuracy", "Balanced Accuracy")
        ]

        selected_metrics = [
            (key, label)
            for key, label in available_metrics
            if key in winner_metrics
        ]

        for i in range(0, len(selected_metrics), 3):

            cols = st.columns(3)

            for col, (key, label) in zip(
                cols,
                selected_metrics[i:i + 3]
            ):

                value = winner_metrics[key]

                col.metric(
                    label,
                    f"{float(value):.2%}"
                )

        st.subheader("Confusion Matrix")

        matrix = winner_metrics["confusion"]

        st.plotly_chart(
            px.imshow(
                matrix,
                x=["Not placed", "Placed"],
                y=["Not placed", "Placed"],
                text_auto=True,
                color_continuous_scale="Blues",
                labels={
                    "x": "Predicted outcome",
                    "y": "Actual outcome",
                    "color": "Count"
                }
            ),
            use_container_width=True
        )

        st.caption(
            "Model selection uses validation balanced "
            "accuracy. Holdout metrics represent internal "
            "evaluation, not external validation."
        )

        from sklearn.inspection import permutation_importance

        if st.button("Calculate feature importance"):

            import hashlib

            h = d[d.placed.notna()]

            mask = h.student_id.map(
                lambda s: int(
                    hashlib.sha256(
                        str(s).encode()
                    ).hexdigest()[:8],
                    16
                ) % 5 == 0
            )

            h = h[mask]

            if len(h):

                h = h.sample(
                    n=min(500, len(h)),
                    random_state=42
                )

                v = permutation_importance(
                    b["model"],
                    h[c.FEATURES],
                    h.placed.astype(int),
                    scoring="balanced_accuracy",
                    n_repeats=3,
                    random_state=42
                )

                st.plotly_chart(
                    px.bar(
                        x=v.importances_mean,
                        y=c.FEATURES,
                        orientation="h",
                        title="Permutation Feature Importance"
                    ),
                    use_container_width=True
                )

    else:

        st.warning("No trained model yet.")


# AGENT ACTIVITY

elif page == "Agent activity":

    st.header("Automated Agent Activity")

    st.caption(
        "Monitor automated data processing, "
        "model updates and report generation."
    )

    activity = c.table("activity")

    st.dataframe(
        activity.iloc[::-1],
        use_container_width=True
    )


# REPORTS

elif page == "Reports":

    st.header("Placement Reports")

    st.caption(
        "Download automatically generated placement reports."
    )

    for name in [
        "latest_report.json",
        "branch_report.csv",
        "predictions.csv"
    ]:

        p = c.DATA / name

        if p.exists():

            st.download_button(
                "Download " + name,
                p.read_bytes(),
                name
            )

    st.download_button(
        "Export student records",
        d.to_csv(index=False),
        "students.csv"
    )
