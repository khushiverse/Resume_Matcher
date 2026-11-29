"""Skill dictionary and skill extraction.

Why a dictionary and not a trained NER model?
  * We have no token-level skill annotations to train an NER model on.
  * A dictionary is transparent: every extracted skill can be traced to a matched phrase.
The cost is recall: a skill that is not listed here is invisible to the system.

Format: one skill per entry, "Canonical Name|alias|alias". Matching ignores case.
"""
import re

_RAW = """
# programming and web
Python|Java|JavaScript|TypeScript|C++|C#|Golang|Rust|Scala|Ruby|PHP|Swift|Kotlin|MATLAB|Julia
SQL;PostgreSQL|Postgres;MySQL;MongoDB;Redis;Snowflake;BigQuery;SQL Server|MSSQL;DynamoDB;Elasticsearch;Oracle Database|Oracle DB
React|React.js|ReactJS;Angular|AngularJS;Vue.js|VueJS;Node.js|NodeJS;Django;Flask;FastAPI;Spring Boot|Spring Framework;.NET|ASP.NET|.NET Core
HTML|HTML5|HTML/CSS;CSS|CSS3|HTML/CSS|CSS-in-JS;GraphQL;REST APIs|REST API|RESTful|RESTful APIs;gRPC;Microservices|microservice;System Design;Git|GitHub|GitLab;Unit Testing|TDD|test-driven development;Selenium;Postman;UML;WebSockets;SAP ABAP|ABAP;SAP Fiori|Fiori;Embedded Systems
# cloud and devops
AWS|Amazon Web Services;Azure|Microsoft Azure;GCP|Google Cloud|Google Cloud Platform;Docker;Kubernetes|K8s;Terraform;Ansible;Puppet;Chef Infra;CloudFormation;Packer;Vagrant;Consul;Helm;ArgoCD|Argo CD;Istio;Service Mesh
CI/CD|CICD|continuous integration|continuous delivery|continuous deployment;Jenkins;GitHub Actions;GitLab CI|GitLab CI/CD;CircleCI;Azure DevOps;Linux|Unix;Bash|shell scripting;PowerShell;Windows Server
Prometheus;Grafana;Datadog;New Relic;Splunk;ELK Stack|ELK;Kafka;Load Balancing;DNS;Computer Networking|network engineering|network protocols|TCP/IP|Networking;VPN;SSL/TLS|TLS;Observability
# data and ML
Machine Learning|ML models;Deep Learning;NLP|natural language processing;Computer Vision;LLMs|LLM|large language models|generative AI;RAG|retrieval augmented generation|retrieval-augmented generation;Transformers;Fine-tuning|fine tuning;Reinforcement Learning;Recommendation Systems|recommender systems;Time Series Analysis|time series|time-series;Feature Engineering;Statistical Modeling|statistical modelling|statistical analysis;Statistics;Causal Inference;A/B Testing|AB testing;MLOps
TensorFlow;PyTorch;scikit-learn|sklearn;XGBoost;Pandas;NumPy;Spark|PySpark|Apache Spark;Hadoop;Airflow;Databricks;MLflow;Kubeflow;SageMaker;Jupyter;ETL|ELT|data pipelines|data pipeline;Data Warehousing|data warehouse;Data Modeling|data modelling
Data Analysis|data analytics;Business Intelligence;Tableau;Power BI|PowerBI;Looker;SPSS;SAS;Data Visualization|data visualisation
# security
Cybersecurity|information security|infosec;Penetration Testing|pen testing|pentesting|pen tests;Vulnerability Assessment|vulnerability management|vulnerability scanning;Threat Modeling|threat modelling;Threat Intelligence;Incident Response;Malware Analysis;Forensics|digital forensics;SIEM;SOC Operations|security operations;IDS/IPS|intrusion detection;Firewalls|firewall;EDR;IAM|identity and access management;PAM|privileged access management;SSO|single sign-on;SAML;Zero Trust;Cloud Security|AWS Security|Azure Security;SAST;DAST;SCA|software composition analysis;OWASP;NIST;ISO 27001;GRC;Kali Linux;Wireshark;CrowdStrike;Palo Alto Networks|Palo Alto
# product and project
Agile;Scrum;Kanban;Waterfall;Jira;Confluence;Asana;Monday.com;MS Project|Microsoft Project;Project Management;Program Management;Product Strategy;Product Roadmap|roadmapping|product roadmaps|roadmaps;PRDs|PRD|product requirements documents;User Stories|user story;Requirements Gathering|requirements elicitation;Feature Prioritization|prioritization;Backlog Management;OKRs|OKR;KPI Tracking|KPIs;Stakeholder Management;Go-to-Market Strategy|go-to-market|GTM;Market Research;Competitive Analysis;Customer Discovery|customer research|customer interviews;Business Cases|business case;Mixpanel;Amplitude;Revenue Optimization;Change Management
# design
Figma;Sketch;Adobe XD;InVision;Photoshop;Illustrator;InDesign;After Effects;Adobe Creative Suite|Adobe Creative Cloud;Canva;Storybook;UX Design|user experience design|UX/UI;UI Design|user interface design;User Research|UX research;Usability Testing;Wireframing|wireframes;Prototyping|prototypes;Interaction Design;Visual Design;Design Systems|design system;Design Thinking;Information Architecture;Journey Mapping|journey maps;User Personas|persona development;Typography;Color Theory;Motion Design|motion graphics;Responsive Design;Accessibility|WCAG|Section 508|accessibility standards;Photography;Video Production|video editing
# finance
Financial Modeling|financial modelling|financial models;Financial Reporting;Financial Analysis;FP&A|financial planning and analysis|financial planning & analysis;Valuation;DCF|discounted cash flow;M&A|mergers and acquisitions;Due Diligence;Accounting;GAAP|US GAAP;IFRS;SOX|SOX Compliance|Sarbanes-Oxley;Audit|auditing|audits;Tax|taxation;Budgeting|budgets;Forecasting;Variance Analysis;Risk Management;Risk Assessment;Credit Analysis;Equities;Fixed Income;Derivatives;Portfolio Management;Treasury;Basel III;Bloomberg|Bloomberg Terminal;Oracle Financials;NetSuite;QuickBooks;Reconciliation|reconciliations;Accounts Payable;Accounts Receivable;VBA
# office and enterprise
PowerPoint;Microsoft Word|MS Word;Google Workspace;Microsoft Office|MS Office|Office 365|Microsoft 365;SAP;Oracle;ERP;CRM;Salesforce;HubSpot|HubSpot CRM
# legal
Legal Research;Legal Writing;Contract Drafting|drafting contracts|draft contracts;Contract Review|reviewing contracts;Contract Negotiation|negotiating contracts;Contract Lifecycle Management|CLM;Litigation|Litigation Management;E-Discovery|eDiscovery;Westlaw;LexisNexis;Relativity;Memoranda;Briefs|legal briefs;Corporate Governance;Intellectual Property;Patent Law|patent prosecution;Trademark|trademarks;Securities Law;Employment Law;Labor Relations;Mediation;Arbitration;GDPR;CCPA|CPRA;AML/KYC|AML|KYC|anti-money laundering;Regulatory Compliance;Policy Development
# HR
Talent Acquisition;Recruiting|recruitment;Sourcing;Onboarding;Offboarding;Employee Relations;Performance Management;Compensation|Compensation & Benefits;Benefits Administration;Payroll|Payroll Administration;HRIS;Workday;SAP SuccessFactors|SuccessFactors;ADP;BambooHR;Greenhouse;Lever ATS;ATS|applicant tracking system;LinkedIn Recruiter;Organizational Development;Training and Development|Training & Development|employee training;DEI|Diversity & Inclusion|Diversity and Inclusion|DEI Programs;Survey Design|survey tools;FMLA;FLSA;EEOC;ADA Compliance|ADA;SHRM-CP|SHRM;PHR
# sales and marketing
Enterprise Sales;B2B Sales;SaaS Sales;Consultative Selling;Solution Selling;SPIN Selling;Cold Calling;Outbound Prospecting|prospecting;Lead Generation|demand generation;Lead Scoring;Pipeline Management|sales pipeline;Account Management|Key Account Strategy;Objection Handling;Closing Deals|Closing;Sales Forecasting;Sales Analytics;Sales Enablement;Channel Partnerships|channel sales;Territory Management;Quota Attainment|sales quota|quota;CRM Administration;Customer Success;Renewals;Negotiation|negotiations
SEO|search engine optimization;SEM|search engine marketing;Google Ads|AdWords;Meta Ads|Facebook Ads;Google Analytics;Marketo;Salesforce Marketing Cloud|Marketing Cloud;Marketing Automation;Email Marketing;Content Marketing;Content Strategy;Content Creation;Copywriting;Editorial Calendar;Social Media Marketing|social media;Campaign Management;Brand Strategy|brand management;Customer Segmentation;Conversion Optimization|conversion rate optimization|CRO;Growth Hacking|growth marketing;Public Relations;Event Planning|event management;WordPress
# manufacturing and supply chain
Lean Manufacturing;Six Sigma|Lean Six Sigma;Kaizen;5S;FMEA;Root Cause Analysis;Quality Management|quality assurance|quality control;ISO 9001;ISO 14001;OSHA;Safety Management|workplace safety;Environmental Compliance;Production Planning;Capacity Planning;MRP;Inventory Management;Supply Chain Management|supply chain;Logistics;Procurement;Warehousing;Process Improvement;AutoCAD;SolidWorks;CAD
# education
Instructional Design;Curriculum Development|curriculum design|curriculum mapping;ADDIE|ADDIE model;Assessment Design;Learning Outcomes;E-Learning|eLearning;Blended Learning;Educational Technology|EdTech;LMS|LMS Administration|learning management system;Canvas LMS|Canvas;Moodle;Blackboard;Google Classroom;Articulate Storyline|Articulate|Storyline;Adobe Captivate|Captivate;SCORM;FERPA;Accreditation;Academic Advising;Student Engagement;Student Success;Student Analytics;Retention Analysis;Grant Writing
# healthcare and biotech
HIPAA;EHR|EMR|EHR/EMR|electronic health records;Epic;Cerner;HL7;FHIR;ICD-10;CPT Coding|CPT;Medical Terminology;Patient Safety;Quality Improvement;Clinical Trials|clinical trial|clinical research;Protocol Development;Regulatory Affairs;FDA Regulations|FDA regulatory;510(k);PMA;GMP|cGMP;GLP;IRB;Pharmacovigilance;Biostatistics;PCR;ELISA;Laboratory Techniques|lab techniques;Scientific Writing;Research Methods
# general
Communication|communication skills;Leadership|team leadership;Teamwork|collaboration;Problem Solving|problem-solving;Presentation Skills|presentations;Technical Writing;Mentoring|coaching;Customer Service;Time Management
# other
R Programming;Go Language
"""

# Soft skills are reported but not counted in the "8/10" skill match: almost every resume
# and job description mentions them, so they do not separate candidates.
SOFT_SKILLS = {"Communication", "Leadership", "Teamwork", "Problem Solving",
               "Presentation Skills", "Mentoring", "Time Management"}


def _load() -> dict:
    skills = {}
    for line in _RAW.strip().splitlines():
        if line.startswith("#"):
            continue
        # The first block uses "|" to separate plain skill names that have no aliases.
        entries = line.split(";") if ";" in line else line.split("|")
        for entry in entries:
            names = entry.strip().split("|")
            skills.setdefault(names[0], []).extend(names)
    return skills


SKILLS = _load()

# Words that are also ordinary English. They are only accepted with this exact capitalisation.
_CASE_SENSITIVE = {"Swift", "Rust", "Sketch", "Epic", "Storybook", "Consul", "Helm", "Packer",
                   "Looker", "Canvas", "Blackboard", "Articulate", "Storyline", "Captivate",
                   "Julia", "Ruby", "Scala", "SAS", "SCA", "PAM", "PMA", "CAD", "ATS", "ADA",
                   "PHR", "GLP", "ELK", "SEM", "CRO", "Spark", "Transformers", "Relativity",
                   "Workday", "Greenhouse", "Closing", "Networking", "Amplitude", "Illustrator", "Excel", "RAG", "CPT"}


def _boundary(pattern: str) -> str:
    # Like \b, but also correct for names such as "C++", "C#", ".NET" and "510(k)".
    return r"(?<![A-Za-z0-9])" + pattern + r"(?![A-Za-z0-9+#])"


def _compile() -> list:
    compiled = []
    for canonical, aliases in SKILLS.items():
        if canonical in ("R Programming", "Go Language"):
            continue
        insensitive, sensitive = [], []
        for alias in set(aliases) - {"CAD"}:    # handled separately below
            (sensitive if alias in _CASE_SENSITIVE else insensitive).append(re.escape(alias))
        for group, flags in ((insensitive, re.I), (sensitive, 0)):
            if group:
                group.sort(key=len, reverse=True)
                compiled.append((canonical, re.compile(_boundary("(?:" + "|".join(group) + ")"), flags)))
    # "Excel" the product, not the verb "excel in".
    compiled.append(("Excel", re.compile(_boundary(r"(?:MS Excel|Microsoft Excel|Excel(?!\s+(?:in|at)\b))"))))
    # "CAD" is design software, unless it sits next to an amount of money (Canadian dollars).
    compiled.append(("CAD", re.compile(r"(?<![\d$kK] )(?<![A-Za-z0-9$])CAD(?![A-Za-z0-9])(?!\s*\$?\s*\d)")))
    # "R" and "Go" only inside lists ("Python, R, SQL") or with an explicit qualifier.
    compiled.append(("R", re.compile(
        r"(?:(?<=[,/(:|] )|(?<=[,/(|]))R(?=\s*(?:[,/)|;]|$|\s+or\s|\s+and\s))|\bR programming\b|\bR \(", re.M)))
    compiled.append(("Go", re.compile(
        r"(?:(?<=[,/(:|] )|(?<=[,/(|]))Go(?=\s*(?:[,/)|;]|$))|\bGolang\b", re.M)))
    return compiled


_PATTERNS = _compile()


def extract_skills(text: str, include_soft: bool = False) -> set:
    """Return the set of canonical skill names mentioned in `text`."""
    found = {name for name, pattern in _PATTERNS if pattern.search(text)}
    if "Golang" in found:
        found.discard("Golang")
        found.add("Go")
    return found if include_soft else found - SOFT_SKILLS
