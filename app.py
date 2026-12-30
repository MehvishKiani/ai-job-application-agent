
import re
from datetime import date

import fitz
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CareerAI | Career Management",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. SESSION STATE
# ==================================================

DEFAULTS = {
    "navigation": "🏠 Dashboard",
    "cv_text": "",
    "cv_name": "",
    "job_description": "",
    "job_input": "",
    "match_result": None,
    "applications": [],
    "cover_letter_draft": "",
    "company": "",
    "position": "",
    "additional_info": ""
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 3. SKILLS DATABASE
# ==================================================

SKILLS = [
    "Python", "Java", "JavaScript", "C++", "C",
    "SQL", "MySQL", "PostgreSQL", "MongoDB",
    "Excel", "Advanced Excel", "Power BI", "Tableau",
    "Data Analysis", "Data Science",
    "Machine Learning", "Deep Learning",
    "Artificial Intelligence",
    "Natural Language Processing", "NLP",
    "Computer Vision", "TensorFlow", "PyTorch",
    "Scikit-learn", "Pandas", "NumPy",
    "Matplotlib", "Statistics", "Data Visualization",
    "Regression Analysis", "Predictive Analytics",
    "Big Data", "Hadoop", "Spark",
    "LangChain", "LangGraph", "Generative AI",
    "LLM", "Prompt Engineering", "RAG",
    "REST API", "FastAPI", "Flask", "Django",
    "HTML", "CSS", "React", "Git", "GitHub",
    "Docker", "Kubernetes", "AWS", "Azure",
    "Linux", "Agile", "Communication",
    "Problem Solving", "Project Management",
    "PowerPoint", "Word", "Data Cleaning",
    "ETL", "Data Engineering", "MLOps",
    "Streamlit", "OpenCV", "Figma"
]


# ==================================================
# 4. NAVIGATION
# ==================================================

PAGES = [
    "🏠 Dashboard",
    "📄 CV Analyzer",
    "🎯 Job Matching",
    "✉️ Cover Letter",
    "📊 Applications"
]


def navigate(page):
    st.session_state.navigation = page


def clear_job():
    st.session_state.job_input = ""
    st.session_state.job_description = ""
    st.session_state.match_result = None


# ==================================================
# 5. PDF CV EXTRACTION
# ==================================================

def extract_cv_text(uploaded_file):

    document = fitz.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    try:
        pages = [
            page.get_text("text")
            for page in document
        ]

        text = "\n".join(pages).strip()

    finally:
        document.close()

    if not text:
        raise ValueError(
            "No readable text found. Your PDF may be scanned."
        )

    return text


# ==================================================
# 6. SKILL EXTRACTION
# ==================================================

def extract_skills(text):

    text = text.lower()
    found = []

    for skill in SKILLS:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill.lower())
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text):
            found.append(skill)

    return sorted(set(found))


# ==================================================
# 7. JOB MATCHING ENGINE
# ==================================================

def calculate_job_match(cv_text, job_text):

    if not cv_text.strip() or not job_text.strip():
        raise ValueError("CV and job description are required.")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True
    )

    try:
        vectors = vectorizer.fit_transform([
            cv_text,
            job_text
        ])

        similarity = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

    except ValueError:
        similarity = 0.0

    cv_skills = extract_skills(cv_text)
    job_skills = extract_skills(job_text)

    matched = [
        skill for skill in job_skills
        if skill in cv_skills
    ]

    missing = [
        skill for skill in job_skills
        if skill not in cv_skills
    ]

    if job_skills:
        skill_score = len(matched) / len(job_skills)
    else:
        skill_score = similarity

    final_score = (
        similarity * 0.65 +
        skill_score * 0.35
    ) * 100

    final_score = round(final_score, 1)

    if final_score >= 80:
        assessment = "Excellent Match"
    elif final_score >= 60:
        assessment = "Good Match"
    elif final_score >= 40:
        assessment = "Moderate Match"
    else:
        assessment = "Low Match"

    return {
        "score": final_score,
        "assessment": assessment,
        "similarity": round(similarity * 100, 1),
        "skill_score": round(skill_score * 100, 1),
        "cv_skills": cv_skills,
        "job_skills": job_skills,
        "matched_skills": matched,
        "missing_skills": missing
    }


# ==================================================
# 8. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🚀 CareerAI")

    st.caption("YOUR INTELLIGENT CAREER PARTNER")

    st.divider()

    st.markdown("### Navigation")

    st.radio(
        "Choose a page",
        PAGES,
        key="navigation",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Your Workspace")

    if st.session_state.cv_text:
        st.success("CV uploaded")
    else:
        st.warning("CV not uploaded")

    if st.session_state.job_description:
        st.success("Job description saved")
    else:
        st.info("No job saved")

    st.metric(
        "Applications tracked",
        len(st.session_state.applications)
    )

    st.divider()

    st.caption("CareerAI v4.0")
    st.caption("Python | Streamlit | Machine Learning")


# ==================================================
# 9. MAIN HEADER
# ==================================================

st.title("✨ Your Career, Powered by AI")

st.write(
    "Discover opportunities. Match your skills. "
    "Build your professional future."
)

st.divider()


# ==================================================
# 10. DASHBOARD
# ==================================================

if st.session_state.navigation == "🏠 Dashboard":

    st.header("Welcome Back! 👋")

    st.write(
        "Manage your CV, explore job opportunities "
        "and prepare professional applications."
    )

    st.subheader("📊 Workspace Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "CV Status",
            "Uploaded" if st.session_state.cv_text else "Pending"
        )

    with c2:
        st.metric(
            "Job Description",
            "Saved" if st.session_state.job_description else "Pending"
        )

    with c3:
        st.metric(
            "Applications",
            len(st.session_state.applications)
        )

    st.divider()

    st.subheader("⚡ Quick Actions")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("📄 CV Analyzer")

            st.write(
                "Upload your resume and identify "
                "your professional skills."
            )

            st.button(
                "Open CV Analyzer →",
                use_container_width=True,
                on_click=navigate,
                args=("📄 CV Analyzer",)
            )

    with right:

        with st.container(border=True):

            st.subheader("🎯 Job Matching")

            st.write(
                "Compare your CV with job requirements "
                "and identify skill gaps."
            )

            st.button(
                "Open Job Matching →",
                use_container_width=True,
                on_click=navigate,
                args=("🎯 Job Matching",)
            )

    st.divider()

    st.subheader("🧭 How CareerAI Works")

    a, b, c = st.columns(3)

    with a:
        st.info(
            "**01. Upload CV**\n\n"
            "Upload your professional resume."
        )

    with b:
        st.info(
            "**02. Match Jobs**\n\n"
            "Compare your profile with job descriptions."
        )

    with c:
        st.info(
            "**03. Apply Smarter**\n\n"
            "Prepare your application materials."
        )

    if st.session_state.match_result:

        st.divider()

        st.subheader("⭐ Latest Job Match")

        result = st.session_state.match_result

        st.metric(
            "Compatibility",
            f"{result['score']}%"
        )

        st.write(result["assessment"])


# ==================================================
# 11. CV ANALYZER
# ==================================================

elif st.session_state.navigation == "📄 CV Analyzer":

    st.header("📄 CV Analyzer")

    st.write(
        "Upload your resume and extract your professional information."
    )

    uploaded_cv = st.file_uploader(
        "Choose your CV (PDF)",
        type=["pdf"]
    )

    if uploaded_cv:

        if st.button(
            "✨ Extract CV Information",
            type="primary"
        ):

            try:

                cv_text = extract_cv_text(uploaded_cv)

                st.session_state.cv_text = cv_text
                st.session_state.cv_name = uploaded_cv.name
                st.session_state.match_result = None

                st.success("CV successfully processed!")

            except Exception as error:

                st.error(str(error))

    if st.session_state.cv_text:

        st.divider()

        st.subheader("📋 Extracted Resume Information")

        st.caption(
            f"File: {st.session_state.cv_name}"
        )

        st.text_area(
            "CV Content",
            value=st.session_state.cv_text,
            height=300,
            disabled=True
        )

        st.subheader("🧠 Detected Skills")

        skills = extract_skills(st.session_state.cv_text)

        if skills:
            st.write(" | ".join(skills))
        else:
            st.info("No skills detected from the current skill catalogue.")

        st.download_button(
            "⬇️ Download CV Text",
            data=st.session_state.cv_text,
            file_name="extracted_cv.txt",
            mime="text/plain"
        )

        st.button(
            "Continue to Job Matching →",
            on_click=navigate,
            args=("🎯 Job Matching",)
        )


# ==================================================
# 12. JOB MATCHING
# ==================================================

elif st.session_state.navigation == "🎯 Job Matching":

    st.header("🎯 Intelligent Job Matching")

    st.write(
        "Discover how well your professional profile "
        "matches your target opportunity."
    )

    # CV STATUS

    if st.session_state.cv_text:

        st.success(
            f"CV ready: {st.session_state.cv_name}"
        )

    else:

        st.warning("Please upload your CV before analysis.")

        st.button(
            "Upload CV →",
            on_click=navigate,
            args=("📄 CV Analyzer",)
        )

    st.divider()

    # JOB INPUT

    st.subheader("💼 Job Description")

    st.text_area(
        "Paste the complete job description below",
        key="job_input",
        height=250,
        placeholder=(
            "Position: Data Analyst\n\n"
            "Requirements:\n"
            "Python, SQL, Power BI, Statistics...\n\n"
            "Responsibilities:\n"
            "Data analysis, reporting and visualization..."
        )
    )

    save_col, clear_col = st.columns(2)

    with save_col:

        if st.button(
            "💾 Save Job Description",
            type="primary",
            use_container_width=True
        ):

            if st.session_state.job_input.strip():

                st.session_state.job_description = (
                    st.session_state.job_input
                )

                st.session_state.match_result = None

                st.success("Job description saved!")

            else:
                st.error("Please enter a job description.")

    with clear_col:

        st.button(
            "Clear Job Description",
            use_container_width=True,
            on_click=clear_job
        )

    st.divider()

    # RUN ANALYSIS

    st.subheader("🚀 Compatibility Analysis")

    if st.button(
        "Analyze My Job Match ✨",
        type="primary",
        use_container_width=True
    ):

        if not st.session_state.cv_text:

            st.error("Upload your CV first.")

        elif not st.session_state.job_input.strip():

            st.error("Enter a job description first.")

        else:

            with st.spinner("Analyzing your CV and job requirements..."):

                try:

                    result = calculate_job_match(
                        st.session_state.cv_text,
                        st.session_state.job_input
                    )

                    st.session_state.job_description = (
                        st.session_state.job_input
                    )

                    st.session_state.match_result = result

                    st.success("Analysis completed!")

                except Exception as error:

                    st.error(f"Analysis failed: {error}")

    # MATCH RESULTS

    if st.session_state.match_result:

        result = st.session_state.match_result

        st.divider()

        st.header("📊 Job Match Results")

        st.subheader("Overall Compatibility")

        st.title(f"{result['score']}%")

        st.progress(
            int(result["score"]),
            text=result["assessment"]
        )

        st.caption(
            "Score combines 65% text similarity and "
            "35% detected skill coverage."
        )

        # SUBSCORES

        col1, col2 = st.columns(2)

        col1.metric(
            "Text Similarity",
            f"{result['similarity']}%"
        )

        col2.metric(
            "Skill Coverage",
            f"{result['skill_score']}%"
        )

        st.divider()

        # SKILLS

        st.subheader("🧩 Skills Analysis")

        left, right = st.columns(2)

        with left:

            st.markdown("### ✅ Matching Skills")

            st.metric(
                "Skills matched",
                len(result["matched_skills"])
            )

            if result["matched_skills"]:
                for skill in result["matched_skills"]:
                    st.success(skill)
            else:
                st.info("No matching skills detected.")

        with right:

            st.markdown("### 📚 Skills to Improve")

            st.metric(
                "Skills not detected",
                len(result["missing_skills"])
            )

            if result["missing_skills"]:
                for skill in result["missing_skills"]:
                    st.warning(skill)
            else:
                st.success("All catalogued job skills were detected!")

        st.divider()

        st.subheader("💡 Recommendations")

        if result["missing_skills"]:

            st.write(
                "Review these requirements and strengthen "
                "your relevant experience:"
            )

            for skill in result["missing_skills"]:
                st.write(f"• {skill}")

        else:

            st.success(
                "Your CV contains all the catalogued skills "
                "detected in this job description."
            )

        st.info(
            "A missing skill means it was not detected in your CV. "
            "It does not necessarily mean you lack that skill."
        )

        # DOWNLOAD REPORT

        report = f"""
CAREERAI JOB MATCH REPORT

Overall Score: {result['score']}%
Assessment: {result['assessment']}

Text Similarity: {result['similarity']}%
Skill Coverage: {result['skill_score']}%

MATCHED SKILLS:
{', '.join(result['matched_skills'])}

SKILLS TO IMPROVE:
{', '.join(result['missing_skills'])}

CV SKILLS:
{', '.join(result['cv_skills'])}

JOB SKILLS:
{', '.join(result['job_skills'])}
"""

        st.download_button(
            "⬇️ Download Job Match Report",
            data=report,
            file_name="careerai_match_report.txt",
            mime="text/plain"
        )

        st.button(
            "Prepare Cover Letter →",
            on_click=navigate,
            args=("✉️ Cover Letter",)
        )


# ==================================================
# 13. COVER LETTER
# ==================================================

elif st.session_state.navigation == "✉️ Cover Letter":

    st.header("✉️ Cover Letter Generator")

    st.write(
        "Prepare a professional cover letter based on your "
        "CV and target position."
    )

    st.text_input(
        "Company Name",
        key="company",
        placeholder="Enter company name"
    )

    st.text_input(
        "Job Position",
        key="position",
        placeholder="Enter job position"
    )

    st.text_area(
        "Additional information",
        key="additional_info",
        placeholder="Why are you interested in this opportunity?"
    )

    if st.button(
        "Generate Cover Letter",
        type="primary"
    ):

        if not st.session_state.cv_text:

            st.warning("Please upload your CV first.")

        elif not st.session_state.company.strip():

            st.warning("Enter company name.")

        elif not st.session_state.position.strip():

            st.warning("Enter job position.")

        else:

            cv_skills = extract_skills(st.session_state.cv_text)

            skills_text = ", ".join(cv_skills[:10])

            st.session_state.cover_letter_draft = f"""
Dear Hiring Manager,

I am writing to express my interest in the
{st.session_state.position} position at
{st.session_state.company}.

My professional background has helped me develop
technical and analytical capabilities relevant to
this opportunity.

My skills include: {skills_text}.

{st.session_state.additional_info}

I would welcome the opportunity to discuss how my
experience and skills could contribute to your team.

Thank you for your time and consideration.

Kind regards,
[Your Name]
"""

    if st.session_state.cover_letter_draft:

        st.subheader("Your Cover Letter")

        st.text_area(
            "Edit your letter",
            key="letter_editor",
            value=st.session_state.cover_letter_draft,
            height=350
        )

        st.download_button(
            "⬇️ Download Cover Letter",
            data=st.session_state.letter_editor,
            file_name="cover_letter.txt",
            mime="text/plain"
        )

        st.caption(
            "This is a template-based draft, not yet "
            "LLM-generated."
        )


# ==================================================
# 14. APPLICATION TRACKER
# ==================================================

elif st.session_state.navigation == "📊 Applications":

    st.header("📊 Application Tracker")

    st.write(
        "Manage and monitor your job application progress."
    )

    with st.form("application_form"):

        company = st.text_input(
            "Company Name",
            placeholder="Enter company"
        )

        position = st.text_input(
            "Job Position",
            placeholder="Enter job position"
        )

        status = st.selectbox(
            "Application Status",
            [
                "Interested",
                "Applied",
                "Interview",
                "Shortlisted",
                "Rejected",
                "Offer Received"
            ]
        )

        submitted = st.form_submit_button(
            "Add Application"
        )

        if submitted:

            if company.strip() and position.strip():

                st.session_state.applications.append({
                    "Company": company.strip(),
                    "Position": position.strip(),
                    "Status": status,
                    "Date Added": str(date.today())
                })

                st.success("Application added!")

            else:

                st.error(
                    "Please enter company name and position."
                )

    st.divider()

    applications = st.session_state.applications

    if applications:

        df = pd.DataFrame(applications)

        st.subheader("Application History")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Export Applications",
            data=df.to_csv(index=False),
            file_name="applications.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No applications yet. Add your first application above."
        )


# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.caption(
    "🚀 CareerAI | Built with Python, Streamlit "
    "and Machine Learning"
)
