
import re
from functools import lru_cache

import pandas as pd
import core as c


# ==========================================
# LOAD HUGGING FACE MODEL
# ==========================================

@lru_cache(maxsize=1)
def load():

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    name = "Qwen/Qwen2.5-0.5B-Instruct"

    torch.set_num_threads(4)

    tokenizer = AutoTokenizer.from_pretrained(name)

    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.float32
    ).eval()

    return tokenizer, model


# ==========================================
# LLM GENERATION
# ==========================================

def generate(prompt):

    import torch

    tokenizer, model = load()

    text = tokenizer.apply_chat_template(
        [
            {
                "role": "system",
                "content": (
                    "You are a campus placement analytics assistant. "
                    "Follow instructions and return only the requested output."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    )

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )


# ==========================================
# COMMON HELPERS
# ==========================================

def contains(question, words):

    return any(
        re.search(
            r"\b" + re.escape(word) + r"\b",
            question
        )
        for word in words
    )


def get_limit(question, default=10):

    match = re.search(
        r"\b(?:top|show|list|display|first)\s+(\d+)\b",
        question
    )

    if match:
        return max(1, min(int(match.group(1)), 100))

    return default


def student_table(data):

    if data.empty:
        return "No matching student records were found."

    columns = [
        "student_id",
        "student_name",
        "branch",
        "cgpa",
        "internships",
        "projects",
        "placed",
        "salary_lpa",
        "job_role",
        "company_type"
    ]

    result = data[
        [col for col in columns if col in data.columns]
    ].copy()

    if "placed" in result.columns:

        result["placed"] = result["placed"].map({
            1: "Placed",
            0: "Not placed"
        }).fillna("Pending")

    return result.rename(columns={
        "student_id": "Student ID",
        "student_name": "Student Name",
        "branch": "Branch",
        "cgpa": "CGPA",
        "internships": "Internships",
        "projects": "Projects",
        "placed": "Placement Status",
        "salary_lpa": "Recorded Salary (LPA)",
        "job_role": "Job Role",
        "company_type": "Company Type"
    })


# ==========================================
# SALARY ANALYTICS
# ==========================================

def salary_response(data, question):

    q = question.lower()

    salary_data = data[
        (data["placed"] == 1) &
        (data["salary_lpa"] > 0)
    ].copy()

    if salary_data.empty:

        return "No positive salary records were found."

    highest = contains(
        q,
        ["highest", "maximum", "largest", "best"]
    )

    lowest = contains(
        q,
        ["lowest", "minimum", "least", "smallest"]
    )

    average = contains(
        q,
        ["average", "mean"]
    )

    branch_question = contains(
        q,
        ["branch", "department", "branches"]
    )

    warning = (
        "\n\n*Salary values are reported as recorded "
        "in the dataset; units require verification.*"
    )

    # Branch-wise salary comparison

    if branch_question:

        stats = (
            salary_data.groupby("branch")["salary_lpa"]
            .agg(["count", "mean", "min", "max"])
            .reset_index()
        )

        metric = "mean" if average else (
            "min" if lowest else "max"
        )

        if highest or lowest:

            index = (
                stats[metric].idxmin()
                if lowest
                else stats[metric].idxmax()
            )

            row = stats.loc[index]

            description = (
                "average salary" if average
                else "minimum salary" if lowest
                else "maximum salary"
            )

            return (
                f"The **{row['branch']}** branch has the "
                f"{'lowest' if lowest else 'highest'} "
                f"{description} of "
                f"**{row[metric]:.2f} LPA**."
                + warning
            )

        return stats.round(2).rename(columns={
            "branch": "Branch",
            "count": "Placed Students with Salary",
            "mean": "Average Salary",
            "min": "Minimum Salary",
            "max": "Maximum Salary"
        })

    # Top N highest-paid students

    if contains(q, ["top"]):

        limit = get_limit(q, 5)

        ranked = salary_data.sort_values(
            "salary_lpa",
            ascending=False
        ).head(limit)

        return student_table(ranked)

    # Highest or lowest individual salary

    if highest or lowest:

        value = (
            salary_data["salary_lpa"].min()
            if lowest
            else salary_data["salary_lpa"].max()
        )

        matches = salary_data[
            salary_data["salary_lpa"] == value
        ]

        title = (
            "Lowest Recorded Salary"
            if lowest
            else "Highest Recorded Salary"
        )

        response = (
            f"### {title}\n\n"
            f"**{value:.2f} LPA**\n\n"
        )

        for _, student in matches.head(20).iterrows():

            response += (
                f"**Student name:** "
                f"{student.get('student_name', 'Unavailable')}\n\n"

                f"**Student ID:** "
                f"{student.get('student_id', 'Unavailable')}\n\n"

                f"**Branch:** "
                f"{student.get('branch', 'Unavailable')}\n\n"

                f"**CGPA:** "
                f"{student.get('cgpa', 'Unavailable')}\n\n"

                f"**Job role:** "
                f"{student.get('job_role', 'Unavailable')}\n\n"

                f"**Company type:** "
                f"{student.get('company_type', 'Unavailable')}\n\n"

                "---\n\n"
            )

        if len(matches) > 20:

            response += (
                f"{len(matches)} students share this salary. "
                "Showing the first 20 records.\n\n"
            )

        return response + warning

    # Average salary

    if average:

        value = salary_data["salary_lpa"].mean()

        return (
            f"The average recorded salary is "
            f"**{value:.2f} LPA**, calculated from "
            f"{len(salary_data):,} placed students "
            "with positive salary records."
            + warning
        )

    # General salary summary

    return (
        "### Salary Summary\n\n"

        f"- Average salary: "
        f"{salary_data.salary_lpa.mean():.2f} LPA\n"

        f"- Highest salary: "
        f"{salary_data.salary_lpa.max():.2f} LPA\n"

        f"- Lowest salary: "
        f"{salary_data.salary_lpa.min():.2f} LPA\n"

        f"- Median salary: "
        f"{salary_data.salary_lpa.median():.2f} LPA\n"

        f"- Students with salary records: "
        f"{len(salary_data):,}"

        + warning
    )


# ==========================================
# BRANCH PLACEMENT COMPARISON
# ==========================================

def branch_comparison(data, question):

    records = data[
        data["placed"].isin([0, 1])
    ]

    if records.empty:

        return "No confirmed placement records are available."

    stats = (
        records.groupby("branch")["placed"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    stats["placement_rate"] = stats["mean"] * 100

    q = question.lower()

    highest = contains(
        q,
        ["highest", "best", "maximum"]
    )

    lowest = contains(
        q,
        ["lowest", "least", "minimum"]
    )

    count_question = contains(
        q,
        ["number", "count", "most", "fewest"]
    ) and not contains(
        q,
        ["rate", "percentage"]
    )

    metric = "sum" if count_question else "placement_rate"

    if highest or lowest or contains(q, ["most", "fewest"]):

        lowest = lowest or contains(q, ["fewest"])

        index = (
            stats[metric].idxmin()
            if lowest
            else stats[metric].idxmax()
        )

        row = stats.loc[index]

        return (
            f"### {'Lowest' if lowest else 'Highest'} "
            "Branch Placement Result\n\n"

            f"**Branch:** {row['branch']}\n\n"

            f"**Placement rate:** "
            f"{row['placement_rate']:.2f}%\n\n"

            f"**Placed students:** {int(row['sum']):,}\n\n"

            f"**Confirmed students:** {int(row['count']):,}"
        )

    return stats[
        ["branch", "count", "sum", "placement_rate"]
    ].rename(columns={
        "branch": "Branch",
        "count": "Confirmed Students",
        "sum": "Placed Students",
        "placement_rate": "Placement Rate (%)"
    }).round(2)


# ==========================================
# PLACEMENT SUMMARY
# ==========================================

def placement_summary(data, question):

    q = question.lower()

    s = c.summary(data)

    if contains(
        q,
        ["how many", "number of", "count", "total"]
    ):

        if contains(q, ["unplaced", "not placed"]):

            return (
                f"There are **{s['unplaced']:,}** "
                "unplaced students."
            )

        if contains(q, ["pending"]):

            return (
                f"There are **{s['pending']:,}** "
                "students with pending placement status."
            )

        if contains(q, ["placed"]):

            return (
                f"There are **{s['placed']:,}** "
                "successfully placed students."
            )

        return (
            f"There are **{s['total']:,}** "
            "students in the selected records."
        )

    if contains(
        q,
        ["placement rate", "placement percentage"]
    ):

        return (
            f"The placement rate is "
            f"**{s['placement_rate']:.2f}%**.\n\n"
            "Pending outcomes are excluded."
        )

    return (
        "### Campus Placement Summary\n\n"

        f"- Total students: **{s['total']:,}**\n"
        f"- Placed students: **{s['placed']:,}**\n"
        f"- Unplaced students: **{s['unplaced']:,}**\n"
        f"- Pending students: **{s['pending']:,}**\n"
        f"- Placement rate: **{s['placement_rate']:.2f}%**"
    )


# ==========================================
# MAIN AI ASSISTANT
# ==========================================

def answer(question, use_llm=True):

    label = "Campus Placement AI Assistant"

    q = question.lower().strip()

    if not q:

        return label, "Please enter a question."

    if q.strip("!.?") in [
        "hi",
        "hello",
        "hey",
        "good morning",
        "good evening"
    ]:

        return label, (
            "Hello! I am your Campus Placement AI Assistant.\n\n"

            "You can ask me about student details, placement "
            "statistics, highest salaries, branch performance, "
            "CGPA, internships, projects and technical skills."
        )

    try:

        d = c.read()

        if d.empty:

            return label, "The student database is empty."

        # ----------------------------------
        # STUDENT ID SEARCH
        # ----------------------------------

        ids = re.findall(
            r"\bS\d+\b",
            question,
            re.I
        )

        if not ids:

            ids = re.findall(
                r"\b(?:student\s+id|id)\s*[:=]?\s*([\w-]+)",
                question,
                re.I
            )

        if ids:

            match = d[
                d["student_id"].astype(str).str.lower().isin(
                    [i.lower() for i in ids]
                )
            ]

            if match.empty:

                return label, "Student ID not found."

            if contains(q, ["salary", "package", "ctc"]):

                return label, salary_response(match, q)

            return label, student_table(match)

        # ----------------------------------
        # STUDENT NAME SEARCH
        # ----------------------------------

        if "student_name" in d.columns:

            match = d[
                d["student_name"].fillna("").map(
                    lambda name: bool(name) and bool(
                        re.search(
                            r"\b" +
                            re.escape(str(name).lower()) +
                            r"\b",
                            q
                        )
                    )
                )
            ]

            if not match.empty:

                if contains(q, ["salary", "package", "ctc"]):

                    return label, salary_response(match, q)

                return label, student_table(match)

        # ----------------------------------
        # BRANCH FILTER
        # ----------------------------------

        branches = [
            branch
            for branch in d["branch"].dropna().unique()
            if re.search(
                r"\b" +
                re.escape(str(branch).lower()) +
                r"\b",
                q
            )
        ]

        if branches:

            d = d[d["branch"].isin(branches)]

        # ----------------------------------
        # SALARY QUESTIONS
        # ----------------------------------

        if contains(
            q,
            ["salary", "salaries", "package", "packages", "ctc"]
        ):

            return label, salary_response(d, q)

        # ----------------------------------
        # PLACEMENT STATUS LISTS
        # ----------------------------------

        if contains(
            q,
            ["show", "list", "display"]
        ):

            limit = get_limit(q)

            if contains(q, ["unplaced", "not placed"]):

                result = d[d["placed"] == 0]

                return label, student_table(
                    result.head(limit)
                )

            if contains(q, ["pending"]) and not contains(
                q,
                ["prediction", "predictions", "predict"]
            ):

                result = d[
                    ~d["placed"].isin([0, 1])
                ]

                return label, student_table(
                    result.head(limit)
                )

            if contains(q, ["placed"]):

                result = d[d["placed"] == 1]

                return label, student_table(
                    result.head(limit)
                )

        # ----------------------------------
        # TOP STUDENTS BY CGPA
        # ----------------------------------

        if contains(q, ["cgpa", "gpa"]) and contains(
            q,
            ["top", "highest", "lowest", "maximum", "minimum"]
        ):

            lowest = contains(
                q,
                ["lowest", "minimum"]
            )

            records = d.dropna(subset=["cgpa"])

            if records.empty:

                return label, "No CGPA records were found."

            if contains(q, ["top"]):

                ranked = records.sort_values(
                    "cgpa",
                    ascending=lowest
                ).head(get_limit(q, 5))

                return label, student_table(ranked)

            value = (
                records.cgpa.min()
                if lowest
                else records.cgpa.max()
            )

            matches = records[
                records.cgpa == value
            ]

            return label, student_table(matches)

        # ----------------------------------
        # BRANCH COMPARISON
        # ----------------------------------

        if contains(
            q,
            ["branch", "branches", "department"]
        ) and contains(
            q,
            [
                "highest",
                "lowest",
                "best",
                "least",
                "maximum",
                "minimum",
                "compare",
                "most",
                "fewest",
                "placement rate",
                "placement percentage"
            ]
        ):

            return label, branch_comparison(d, q)

        # ----------------------------------
        # GENERAL PLACEMENT QUESTIONS
        # ----------------------------------

        analytical_words = [
            "internship",
            "internships",
            "project",
            "projects",
            "cgpa",
            "skill",
            "skills",
            "python",
            "dsa",
            "aptitude",
            "backlogs"
        ]

        if not contains(q, analytical_words):

            if contains(
                q,
                [
                    "how many",
                    "number of",
                    "total students",
                    "placement rate",
                    "placement percentage",
                    "placement summary",
                    "overall placement",
                    "count"
                ]
            ):

                return label, placement_summary(d, q)

        # ----------------------------------
        # PENDING PREDICTIONS
        # ----------------------------------

        def pending_predictions():

            pending = d[
                ~d["placed"].isin([0, 1])
            ]

            if pending.empty:

                return "No pending students are available."

            predictions = c.predictions(pending)

            columns = [
                key for key in [
                    "student_id",
                    "branch",
                    "placement_score",
                    "predicted_placed"
                ]
                if key in predictions.columns
            ]

            return predictions[columns]

        # ----------------------------------
        # RESTRICTED ANALYTICS TOOLS
        # ----------------------------------

        tools = {

            "summary": lambda: placement_summary(d, q),

            "branch": lambda: branch_comparison(d, q),

            "salary": lambda: salary_response(d, q),

            "internships": lambda: c.grouped(
                d,
                "internships"
            ),

            "projects": lambda: c.grouped(
                d,
                "projects"
            ),

            "skills": lambda: c.grouped(
                d,
                "skill_score"
            ),

            "cgpa": lambda: c.grouped(
                d.assign(
                    cgpa_band=d["cgpa"].round()
                ),
                "cgpa_band"
            ),

            "python": lambda: c.grouped(
                d,
                "python_skill"
            ),

            "dsa": lambda: c.grouped(
                d,
                "dsa_skill"
            ),

            "ml": lambda: c.grouped(
                d,
                "ml_skill"
            ),

            "web": lambda: c.grouped(
                d,
                "web_dev_skill"
            ),

            "backlogs": lambda: c.grouped(
                d,
                "backlogs"
            ),

            "aptitude": lambda: c.grouped(
                d.assign(
                    aptitude_band=(
                        d["aptitude_score"] // 10
                    ) * 10
                ),
                "aptitude_band"
            ),

            "pending": pending_predictions
        }

        # ----------------------------------
        # FAST INTENT RECOGNITION
        # ----------------------------------

        keywords = {

            "internships": [
                "internship",
                "internships"
            ],

            "projects": [
                "project",
                "projects"
            ],

            "cgpa": [
                "cgpa",
                "gpa"
            ],

            "python": [
                "python"
            ],

            "dsa": [
                "dsa",
                "data structures"
            ],

            "ml": [
                "machine learning",
                "ml"
            ],

            "web": [
                "web development",
                "web dev"
            ],

            "aptitude": [
                "aptitude"
            ],

            "backlogs": [
                "backlog",
                "backlogs"
            ],

            "skills": [
                "skill",
                "skills"
            ],

            "pending": [
                "pending",
                "predict",
                "prediction",
                "predictions"
            ],

            "branch": [
                "branch",
                "branches",
                "department"
            ],

            "summary": [
                "summary",
                "overview",
                "statistics"
            ]
        }

        intent = None

        for tool, words in keywords.items():

            if contains(q, words):

                intent = tool

                break

        # ----------------------------------
        # HUGGING FACE LLM FALLBACK
        # ----------------------------------

        if intent is None and use_llm:

            try:

                prompt = (
                    "Choose exactly one tool name from: "
                    + ", ".join(tools.keys())
                    + ", unsupported.\n"
                    + "Question: "
                    + question
                )

                result = generate(
                    prompt
                ).strip().lower()

                result = result.strip(" .`\"'")

                if result in tools:

                    intent = result

            except Exception as error:

                c.log(
                    "LLM fallback",
                    str(error)
                )

        # ----------------------------------
        # UNSUPPORTED QUESTIONS
        # ----------------------------------

        if intent is None:

            return label, (
                "I could not identify a supported query.\n\n"

                "Try asking:\n\n"

                "- Which student got the highest salary?\n"
                "- Show top 5 salary students.\n"
                "- Which branch has the highest placement rate?\n"
                "- How many students are unplaced?\n"
                "- Show student S1001.\n"
                "- Analyse Python skills.\n"
                "- Analyse internships."
            )

        # ----------------------------------
        # EXECUTE SELECTED TOOL
        # ----------------------------------

        result = tools[intent]()

        if isinstance(result, pd.DataFrame):

            if result.empty:

                return label, "No matching records were found."

        return label, result

    except Exception as error:

        c.log(
            "Assistant error",
            str(error)
        )

        return label, (
            "Unable to retrieve the requested information.\n\n"
            f"Error: {error}"
        )
