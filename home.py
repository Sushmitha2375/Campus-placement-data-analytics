
import streamlit as st


def show_home():

    st.markdown("""
    <style>

    .hero {
        background: linear-gradient(120deg, #102749, #145B70);
        padding: 45px;
        border-radius: 20px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white !important;
        font-size: 40px;
        margin-bottom: 15px;
    }

    .hero p {
        color: #DCEAF5;
        font-size: 18px;
        line-height: 1.7;
    }

    .feature-card {
        background: white;
        border: 1px solid #DCE5EF;
        border-radius: 15px;
        padding: 25px;
        min-height: 180px;
        margin-bottom: 20px;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.06);
    }

    .feature-card h3 {
        color: #142C50;
        font-size: 21px;
    }

    .feature-card p {
        color: #526579;
        font-size: 15px;
        line-height: 1.6;
    }

    </style>

    <div class="hero">
        <h1>Welcome to Campus Placement AI</h1>
        <p>
        An intelligent platform for campus placement analytics,
        student performance analysis, machine learning predictions
        and automated recruitment screening.
        </p>
        <p>
        Powered by Agentic AI, Machine Learning,
        SQL and Hugging Face Transformers.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Campus image
    st.image(
        "https://images.unsplash.com/photo-1523050854058-8df90110c9f1?w=1200&q=85",
        use_container_width=True
    )

    st.markdown("### Explore the Platform")

    features = [
        (
            "📊 Placement Analytics",
            "Analyse placement trends, branch-wise performance, "
            "CGPA, internships and student skills."
        ),
        (
            "🎯 Placement Prediction",
            "Predict student placement outcomes using "
            "machine learning algorithms."
        ),
        (
            "🏢 Company Eligibility",
            "Automatically group students based on "
            "company recruitment requirements. Coming soon."
        ),
        (
            "🤖 AI Assistant",
            "Ask natural language questions about "
            "student records and placement statistics."
        ),
        (
            "⚡ Automated Workflow",
            "Automatically process new student records "
            "and update analytics using LangGraph."
        ),
        (
            "📈 Model Performance",
            "Evaluate machine learning models using "
            "classification performance metrics."
        )
    ]

    for i in range(0, len(features), 2):

        col1, col2 = st.columns(2)

        for col, feature in zip(
            [col1, col2], features[i:i + 2]
        ):

            with col:

                st.markdown(
                    f"""
                    <div class="feature-card">
                        <h3>{feature[0]}</h3>
                        <p>{feature[1]}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.divider()

    st.markdown("### How It Works")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**01. Upload Data**")
        st.caption("Add or update student records.")

    with col2:
        st.markdown("**02. Process Data**")
        st.caption("Automatically validate and analyse data.")

    with col3:
        st.markdown("**03. Generate Insights**")
        st.caption("Predict and evaluate placement outcomes.")

    with col4:
        st.markdown("**04. View Results**")
        st.caption("Explore dashboards and reports.")

    st.divider()

    left, center, right = st.columns([1, 2, 1])

    with center:

        started = st.button(
            "Get Started →",
            type="primary",
            use_container_width=True
        )

    st.markdown(
        """
        <p style="text-align:center; color:#64748B;">
        Campus Placement AI | Intelligent Recruitment Analytics
        </p>
        """,
        unsafe_allow_html=True
    )

    return started
