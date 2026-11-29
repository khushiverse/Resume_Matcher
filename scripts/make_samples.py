"""Create small fictional sample documents (TXT and PDF) for demos and tests."""
import _bootstrap  # noqa: F401
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

from matcher.config import ROOT

JOB = """Job Title: Data Analyst
Location: Remote

About the Role
We are looking for a Data Analyst to turn business data into clear reports for our teams.

Requirements
- 2+ years of experience in data analysis
- Bachelor's degree in Computer Science, Statistics or a related field
- Strong SQL and Python (Pandas)
- Dashboards in Tableau or Power BI
- Advanced Excel
- Statistics and A/B testing
- Stakeholder management and clear communication

Nice to Have
- Experience with AWS
- Knowledge of Airflow
"""

STRONG = """Asha Verma
Pune, India | asha.verma@example.com

PROFESSIONAL SUMMARY
Data Analyst with 3 years of experience building reporting for retail teams.

SKILLS
SQL, Python, Pandas, Tableau, Power BI, Excel, Statistics, A/B Testing, Stakeholder Management, Git

EXPERIENCE
Data Analyst | Example Retail Co | Jun 2023 - Present
- Built 12 Tableau dashboards used weekly by regional managers
- Automated monthly reporting in Python and SQL, saving two days per month
- Designed A/B tests for pricing changes and presented results to stakeholders

EDUCATION
B.Sc. in Statistics | Example University | 2023
"""

PARTIAL = """Rahul Nair
Bengaluru, India | rahul.nair@example.com

PROFESSIONAL SUMMARY
Junior MIS Executive with 1 year of experience in reporting.

SKILLS
Excel, SQL, PowerPoint, Data Analysis

EXPERIENCE
Junior MIS Executive | Example Logistics | Aug 2025 - Present
- Prepared daily Excel reports for the operations team
- Wrote SQL queries to extract shipment data

EDUCATION
B.Com | Example College | 2025
"""

WEAK = """Meera Iyer
Chennai, India | meera.iyer@example.com

PROFESSIONAL SUMMARY
Graphic Designer with 4 years of experience in branding and social media creatives.

SKILLS
Photoshop, Illustrator, Figma, Typography, Brand Strategy

EXPERIENCE
Graphic Designer | Example Studio | 2022 - Present
- Designed brand identities and campaign creatives for consumer clients

EDUCATION
Bachelor of Fine Arts | Example Institute | 2021
"""


def write_pdf(path, text):
    style = getSampleStyleSheet()["Normal"]
    story = [Paragraph(line or "&nbsp;", style) for line in text.split("\n")]
    SimpleDocTemplate(str(path), pagesize=A4, invariant=1).build(story)


def main():
    folder = ROOT / "data" / "sample"
    folder.mkdir(parents=True, exist_ok=True)
    documents = {"job_data_analyst": JOB, "resume_strong": STRONG,
                 "resume_partial": PARTIAL, "resume_weak": WEAK}
    for name, text in documents.items():
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
        write_pdf(folder / f"{name}.pdf", text)
    print("Wrote", len(documents) * 2, "files to", folder)


if __name__ == "__main__":
    main()
