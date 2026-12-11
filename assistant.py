
import re
from functools import lru_cache
import pandas as pd
import core as c


# Load Hugging Face LLM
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


# Generate LLM response
def generate(prompt):
    import torch

    tokenizer, model = load()

    text = tokenizer.apply_chat_template(
        [
            {
                "role": "system",
                "content": "Follow instructions. Return only requested output."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt")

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


# Format database results
def format_response(intent, data, question):

    q = question.lower()

    if intent == "summary" and isinstance(data, dict):

        if "how many" in q or "number of" in q:

            if "unplaced" in q or "not placed" in q:
                return (
                    f"There are {data['unplaced']:,} "
                    "unplaced students."
                )

            if "pending" in q:
                return (
                    f"There are {data['pending']:,} students "
                    "with pending placement status."
                )

            if "placed" in q:
                return (
                    f"There are {data['placed']:,} "
                    "successfully placed students."
                )

            return (
                f"There are {data['total']:,} "
                "students in the selected records."
            )

        if "placement rate" in q or "placement percentage" in q:
            return (
                f"The placement rate is "
                f"**{data['placement_rate']:.2f}%**."
            )

        if "salary" in q or "package" in q:
            return (
                f"The average recorded salary is "
                f"**{data['average_salary_lpa']:.2f} LPA**."
            )

        return (
            "### Campus Placement Summary\n\n"
            f"- Total students: {data['total']:,}\n"
            f"- Placed students: {data['placed']:,}\n"
            f"- Unplaced students: {data['unplaced']:,}\n"
            f"- Pending students: {data['pending']:,}\n"
            f"- Placement rate: {data['placement_rate']:.2f}%\n"
            f"- Average recorded salary: "
            f"{data['average_salary_lpa']:.2f} LPA"
        )

    if isinstance(data, pd.DataFrame) and data.empty:
        return "No matching records were found."

    return data


# Branch placement comparison
def branch_comparison(data, question):

    records = data[data["placed"].isin([0, 1])]

    if records.empty:
        return "No confirmed placement records are available."

    stats = (
        records.groupby("branch")["placed"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    stats["placement_rate"] = stats["mean"] * 100

    q = question.lower()

    if any(word in q for word in ["highest", "best", "maximum"]):

        best = stats.loc[stats["placement_rate"].idxmax()]

        return (
            f"The **{best['branch']}** branch has the highest "
            f"placement rate of **{best['placement_rate']:.2f}%**.\n\n"
            f"{int(best['sum'])} out of {int(best['count'])} "
            "students with confirmed outcomes are placed."
        )

    if any(word in q for word in ["lowest", "least", "minimum"]):

        worst = stats.loc[stats["placement_rate"].idxmin()]

        return (
            f"The **{worst['branch']}** branch has the lowest "
            f"placement rate of **{worst['placement_rate']:.2f}%**.\n\n"
            f"{int(worst['sum'])} out of {int(worst['count'])} "
            "students with confirmed outcomes are placed."
        )

    return stats[
        ["branch", "count", "sum", "placement_rate"]
    ].rename(columns={
        "branch": "Branch",
        "count": "Confirmed Students",
        "sum": "Placed Students",
        "placement_rate": "Placement Rate (%)"
    }).round(2)


# Main AI assistant
def answer(question, use_llm=True):

    d = c.read()
    q = question.lower().strip()

    label = "Campus Placement AI Assistant"

    if not q:
        return label, "Please enter a question."

    if q in ["hi", "hello", "hey", "good morning"]:
        return label, (
            "Hello! I am your Campus Placement AI Assistant. "
            "You can ask me about student records, placement "
            "rates, salaries, CGPA, internships and skills."
        )

    # Search student by ID
    ids = re.findall(r"\bS\d+\b", question, re.I)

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

        return label, format_response(
            "student", match, question
        )

    # Search student by name
    if "student_name" in d.columns:

        match = d[
            d["student_name"].fillna("").map(
                lambda name: bool(name) and bool(
                    re.search(
                        r"\b" + re.escape(str(name).lower()) + r"\b",
                        q
                    )
                )
            )
        ]

        if not match.empty:
            return label, match

    # Filter by branch
    branches = [
        str(branch)
        for branch in d["branch"].dropna().unique()
        if re.search(
            r"\b" + re.escape(str(branch).lower()) + r"\b",
            q
        )
    ]

    if branches:
        d = d[d["branch"].isin(branches)]

    # Direct student listing
    if any(word in q for word in ["show", "list", "display"]):

        limit_match = re.search(r"\b(\d+)\b", q)
        limit = min(int(limit_match.group(1)), 100) if limit_match else 10

        if "unplaced" in q or "not placed" in q:
            result = d[d["placed"] == 0].head(limit)
            return label, format_response(
                "students", result, question
            )

        if "pending" in q:
            result = d[~d["placed"].isin([0, 1])].head(limit)
            return label, format_response(
                "students", result, question
            )

        if "placed" in q:
            result = d[d["placed"] == 1].head(limit)
            return label, format_response(
                "students", result, question
            )

    # Branch comparison
    if (
        "branch" in q or "department" in q
    ) and any(
        word in q for word in [
            "highest", "lowest", "best", "least",
            "maximum", "minimum", "compare",
            "placement rate", "placement percentage"
        ]
    ):
        return label, branch_comparison(d, question)

    # Pending student predictions
    def pending_predictions():
        predictions = c.predictions(d)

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

    # Restricted database tools
    tools = {

        "summary": lambda: c.summary(d),

        "branch": lambda: c.grouped(d, "branch"),

        "internships": lambda: c.grouped(d, "internships"),

        "projects": lambda: c.grouped(d, "projects"),

        "skills": lambda: c.grouped(d, "skill_score"),

        "cgpa": lambda: c.grouped(
            d.assign(cgpa_band=d["cgpa"].round()),
            "cgpa_band"
        ),

        "salary": lambda: d[
            (d["placed"] == 1) &
            (d["salary_lpa"] > 0)
        ].groupby("branch")["salary_lpa"].agg(
            ["count", "mean", "min", "max"]
        ).reset_index(),

        "pending": pending_predictions,

        "python": lambda: c.grouped(d, "python_skill"),

        "dsa": lambda: c.grouped(d, "dsa_skill"),

        "aptitude": lambda: c.grouped(
            d.assign(
                aptitude_band=(d["aptitude_score"] // 10) * 10
            ),
            "aptitude_band"
        )
    }

    intent = None

    # Fast rule-based recognition for common questions
    if any(word in q for word in ["how many", "number of"]):
        if not any(word in q for word in [
            "internship", "project", "cgpa", "skill",
            "python", "dsa", "aptitude"
        ]):
            intent = "summary"

    if intent is None and any(word in q for word in [
        "average salary", "average package",
        "overall placement", "placement summary",
        "total students"
    ]):
        intent = "summary"

    if intent is None and (
        "placement rate" in q or "placement percentage" in q
    ) and not any(word in q for word in [
        "cgpa", "internship", "project", "skill",
        "python", "dsa", "aptitude"
    ]):
        intent = "summary"

    # Keyword recognition
    if intent is None:

        keywords = {
            "salary": ["salary", "package", "ctc"],
            "internships": ["internship"],
            "projects": ["project"],
            "cgpa": ["cgpa", "gpa"],
            "python": ["python"],
            "dsa": ["dsa", "data structures"],
            "aptitude": ["aptitude"],
            "skills": ["skill"],
            "pending": ["pending", "prediction", "predict"],
            "branch": ["branch", "department"],
            "summary": ["summary", "statistics", "overview"]
        }

        for tool, words in keywords.items():
            if any(word in q for word in words):
                intent = tool
                break

    # Hugging Face LLM for unfamiliar questions
    if intent is None and use_llm:

        try:
            result = generate(
                "Choose exactly one tool name from: "
                + ", ".join(tools)
                + ", unsupported. "
                + "Question: "
                + question
            ).strip().lower()

            result = result.strip(" .`\"'")

            if result in tools:
                intent = result

        except Exception as error:
            c.log("LLM fallback", str(error))

    # Handle unsupported questions
    if intent is None:
        return label, (
            "I could not identify a supported database query. "
            "Please ask about student records, placement rates, "
            "branches, salaries, CGPA, internships, projects "
            "or technical skills."
        )

    # Execute selected tool
    try:

        data = tools[intent]()

        response = format_response(
            intent,
            data,
            question
        )

        return label, response

    except Exception as error:

        c.log("Assistant error", str(error))

        return label, (
            "Unable to retrieve the requested information. "
            f"Error: {error}"
        )
