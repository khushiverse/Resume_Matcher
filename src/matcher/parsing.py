"""Turn raw resume / job-description text into structured fields (rule-based)."""
import datetime as dt
import re
from functools import lru_cache

from .skills import extract_skills

# --------------------------------------------------------------------------- cleaning
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)\S+|\blinkedin\.com/\S+", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3,5})[\s.-]?\d{3}[\s.-]?\d{3,4}(?!\w)")


def clean_text(text: str) -> str:
    """Normalise encoding noise, markdown escapes and bullets. Keeps line breaks."""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    text = text.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-")
    text = re.sub(r"\\([+\-&#.()*_!\[\]`~>|])", r"\1", text)   # "5\+ years" -> "5+ years"
    text = text.replace("**", "").replace("[Company]", "Company")
    text = re.sub(r"^[ \t]*(?:[*\u2022\u25aa\u25a0\u25cf\u2023+>-]|#{1,6})[ \t]+", "", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def remove_pii(text: str) -> str:
    """Remove e-mail addresses, links and phone numbers. They say nothing about job fit."""
    for pattern in (_EMAIL, _URL, _PHONE):
        text = pattern.sub(" ", text)
    return text


_LOCATION = re.compile(r"^[A-Z][A-Za-z. ]+, ?[A-Z]{2}\b[ |,\d-]*$")
_NAME = re.compile(r"[A-Z][A-Za-z'.-]+(?: [A-Z][A-Za-z'.-]*){1,3}")


def remove_identity_lines(text: str) -> str:
    """Drop a leading name line and "City, ST" lines so that who the candidate is, or where
    they live, cannot influence the score. Best effort: unusual layouts can slip through."""
    lines = text.split("\n")
    kept, seen = [], 0
    for line in lines:
        s = line.strip(" |\t\u2022\u2666")
        if s and seen < 4:
            seen += 1
            is_name = (seen == 1 and _NAME.fullmatch(s) and not re.search(
                r"(?i)summary|profile|resume|experience|education|skills|objective|" + _ROLE, s))
            if is_name or _LOCATION.match(s):
                continue
        kept.append(line)
    return "\n".join(kept).strip()


# --------------------------------------------------------------------------- resume sections
_RESUME_HEADINGS = {
    "summary": r"(?:professional |career )?(?:summary|profile|objective)|about me",
    "skills": r"(?:technical |key |core )?(?:skills|competencies)(?: ?/ ?core competencies)?|areas of expertise",
    "experience": r"(?:professional |work |relevant )?experience|employment(?: history)?|work history",
    "education": r"education(?: and training| & training)?|academic (?:background|qualifications)",
    "other": r"projects|awards.*|volunteer.*|professional development|certifications?.*|training.*|interests|languages|references",
}


def split_resume(text: str) -> dict:
    """Split a resume into sections. Text before the first heading goes to 'header'."""
    sections, current = {"header": []}, "header"
    for line in text.split("\n"):
        stripped = line.strip().rstrip(":").strip()
        match = None
        if 0 < len(stripped) <= 45:
            match = next((name for name, pat in _RESUME_HEADINGS.items()
                          if re.fullmatch(pat, stripped, re.I)), None)
        if match:
            current = match
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


# --------------------------------------------------------------------------- experience
_MONTHS = {m: i + 1 for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split())}
_DATE = r"(?:(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)|(?:(\d{1,2})/))?((?:19|20)\d{2})"
_RANGE = re.compile(_DATE + r"\s*(?:-|to|until)\s*(?:" + _DATE + r"|(present|current|now|to date|till date|date))", re.I)
_STATED = re.compile(r"(\d{1,2})(?:\s*-\s*(\d{1,2}))?\s*\+?\s*years?(?:'| of)?\s*(?:[\w/&-]+\s){0,4}?experience", re.I)
_STATED_2 = re.compile(r"(?:with|bringing|over)\s+(\d{1,2})(?:\s*-\s*(\d{1,2}))?\s*\+?\s*years?", re.I)


def _month_index(month_name, month_num, year, default_month):
    if month_name:
        month = _MONTHS[month_name.lower()[:3]]
    elif month_num and 1 <= int(month_num) <= 12:
        month = int(month_num)
    else:
        month = default_month
    return int(year) * 12 + month - 1


def years_from_dates(text: str, as_of=None) -> float:
    """Total years covered by the date ranges in `text`. Overlapping jobs count once."""
    as_of = as_of or (dt.date.today().year, dt.date.today().month)
    now = as_of[0] * 12 + as_of[1] - 1
    spans = []
    for m in _RANGE.finditer(text):
        start = _month_index(m[1], m[2], m[3], 1)
        end = now if m[7] else _month_index(m[4], m[5], m[6], 1)
        end = min(end, now)
        if 1960 * 12 <= start < end:
            spans.append((start, end))
    total, last_end = 0, -1
    for start, end in sorted(spans):
        total += max(0, end - max(start, last_end))
        last_end = max(last_end, end)
    return round(total / 12, 1)


def resume_experience_years(sections: dict, as_of=None):
    """Prefer the number the candidate states; otherwise compute it from job dates."""
    intro = sections.get("header", "") + "\n" + sections.get("summary", "")
    stated = _STATED.search(intro) or _STATED_2.search(intro)
    if stated:
        low, high = int(stated[1]), int(stated[2] or stated[1])
        return (low + high) / 2, "stated in summary"
    body = sections.get("experience")
    if not body:  # no recognisable heading: use everything except education
        body = "\n".join(v for k, v in sections.items() if k != "education")
    years = years_from_dates(body, as_of)
    return (years, "computed from job dates") if years else (None, "not found")


_REQ_YEARS = re.compile(
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|to)\s*(\d{1,2})\s*\+?)?\s*(?:\(?\w*\)?\s*)?(?:years?|yrs?)", re.I)


def required_experience_years(jd: str):
    """Minimum years of experience the job asks for, or None if it does not say."""
    found = []
    for line in jd.split("\n"):
        # A requirement either mentions experience, or is a short bullet such as "3-6 years".
        if not (re.search(r"experien|minimum|at least|success in", line, re.I)
                or (len(line) < 140 and _REQ_YEARS.match(line.strip()))):
            continue
        for m in _REQ_YEARS.finditer(line):
            before = line[max(0, m.start() - 30):m.start()].lower()
            if re.search(r"(?:for (?:over |more than |nearly )?|years of age|age of |bring over |places for )$", before):
                continue  # "for over 50 years, our company..." is not a requirement
            years = int(m[1])
            if years <= 20 and not re.match(r"\s*(?:of age|old)", line[m.end():], re.I):
                found.append(years)
    # "10+ years overall, including 5 in leadership" -> the overall (largest) minimum.
    return max(found) if found else None


# --------------------------------------------------------------------------- education
EDUCATION_LEVELS = {0: "Not found", 1: "High school", 2: "Diploma / Associate",
                    3: "Bachelor's", 4: "Master's", 5: "Doctorate / JD / MD"}
_DEGREES = [  # (level, case-insensitive pattern, case-sensitive pattern)
    (5, r"ph\.?\s?d\b|doctorate|doctoral|juris doctor|doctor of", r"\bJ\.?D\.?(?![A-Za-z])|\bM\.D\.|\bMD degree"),
    (4, r"master'?s (?:degree|in|of)|master of|masters? degree|\bmba\b|\bm\.?sc\b|\bm\.?tech\b|\bllm degree|advanced degree|\bmaster's\b",
        r"\bM\.S\.|\bM\.A\.|\bMS (?:in|degree)\b|\bMCA\b|\bMPH\b|\bM\.Ed\b"),
    (3, r"bachelor|\bb\.?sc\b|\bb\.?tech\b|undergraduate degree|four[- ]year degree|\bllb\b",
        r"\bB\.S\.|\bB\.A\.|\bB\.E\.|\bBS/|\bBA/|\bBS (?:in|degree)\b|\bBA (?:in|degree)\b|\bBBA\b|\bBCA\b|\bB\.Com\b|\bBFA\b"),
    (2, r"associate'?s? degree|associate of|\bdiploma in\b|polytechnic diploma", r"\bA\.A\.S?\."),
    (1, r"high school|\bged\b|secondary school", r"(?!x)x"),
]


def _degree_levels(text: str) -> set:
    return {level for level, ci, cs in _DEGREES if re.search(ci, text, re.I) or re.search(cs, text)}


def resume_education(sections: dict, full_text: str):
    section = sections.get("education", "")
    levels = _degree_levels(section) or _degree_levels(full_text)
    detail = next((l.strip() for l in section.split("\n") if l.strip()), "")
    return max(levels, default=0), detail[:140]


def required_education(required_text: str) -> int:
    """Lowest degree named in the required part ("Bachelor's or Master's" -> Bachelor's)."""
    return min(_degree_levels(required_text), default=0)


_FIELDS = {
    "computing": r"computer science|software engineering|information (?:technology|systems)|computing",
    "data": r"data science|statistics|mathematics|analytics|machine learning",
    "security": r"cyber ?security|information security",
    "engineering": r"(?:mechanical|electrical|industrial|civil|manufacturing|chemical) engineering|\bengineering\b",
    "business": r"business|management|mba|economics|marketing|commerce",
    "finance": r"finance|accounting",
    "legal": r"\blaw\b|legal|juris",
    "health": r"health|biology|biotech|nursing|pharma|life science|biochem|medicine",
    "hr": r"human resources|psychology|organizational",
    "design": r"design|fine arts|human[- ]computer interaction|\bhci\b",
    "education": r"education|instructional",
    "communication": r"communications?|journalism|english",
}


def study_fields(text: str) -> set:
    return {name for name, pat in _FIELDS.items() if re.search(pat, text, re.I)}


_CERTS = ["PMP", "CAPM", "CSM", "CSPO", "CISSP", "CISM", "CISA", "CEH", "OSCP", "Security+", "CCNA",
          "CCNP", "AWS Certified", "Azure Certified", "CKA", "CPA", "CFA", "FRM", "CMA",
          "SHRM-CP", "SHRM-SCP", "PHR", "SPHR", "Six Sigma Green Belt", "Six Sigma Black Belt",
          "ITIL", "Salesforce Certified", "Google Analytics Certified", "RHIA", "CCRA", "CPLP"]


def extract_certifications(text: str) -> list:
    return [c for c in _CERTS
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(c) + r"(?![A-Za-z0-9])", text)]


# --------------------------------------------------------------------------- titles / seniority
SENIORITY_NAMES = {0: "Entry", 1: "Mid", 2: "Senior", 3: "Lead+"}


def seniority_from_title(title: str):
    t = title.lower()
    if re.search(r"\b(?:intern|junior|jr\.?|entry|graduate|trainee|assistant|associate(?! director))\b", t):
        return 0
    if re.search(r"\b(?:director|head|vp|vice president|chief|principal|lead)\b", t):
        return 3
    if re.search(r"\b(?:senior|sr\.?|staff)\b", t):
        return 2
    return None


_ROLE = (r"(?:engineer|developer|manager|analyst|designer|specialist|director|counsel|coordinator|"
         r"consultant|architect|scientist|administrator|officer|lead|representative|associate|advisor|"
         r"recruiter|attorney|paralegal|strategist|executive|president|researcher|technician|writer|"
         r"creator|owner|partner|generalist|supervisor|planner|trainer|instructor|intern|head of [\w&]+)")


def jd_title(jd: str) -> str:
    """Best guess of the job title: an explicit "Title:" line, a short line naming a role,
    or a phrase such as "we are seeking a Data Analyst"."""
    lines = [l.strip() for l in jd.split("\n") if l.strip()]
    for line in lines[:8]:
        m = re.match(r"(?:job )?(?:title|position|role)\s*:\s*(.+)", line, re.I)
        if m:
            return m[1][:100]
    for line in lines[:10]:
        if len(line) <= 80 and not line.endswith(".") and re.search(r"\b" + _ROLE + r"\b", line, re.I):
            return re.sub(r"(?i)^(?:job summary|job description)\s*:?\s*", "", line)
    m = re.search(r"\b(?:[Aa]s an?|[Ss]eeking an?|[Ll]ooking for an?|[Hh]iring an?)\s+"
                  r"((?:[\w/&,-]+ ){0,5}?" + _ROLE + r")\b", jd, re.I)
    if not m:
        return ""
    return re.sub(r"^(?:[a-z-]+,? (?:and )?)+(?=[A-Z])", "", m[1])   # drop leading adjectives


def resume_titles(sections: dict, full_text: str):
    """(headline: latest job title + summary role, text of all job titles)."""
    body = sections.get("experience", "")
    titles = [l.split("|")[0].strip() for l in body.split("\n") if "|" in l]
    if not titles:
        titles = [l.strip() for l in body.split("\n") if 3 < len(l.strip()) <= 60
                  and not l.strip().endswith(".") and not _RANGE.search(l)][:5]
    summary = sections.get("summary", "")
    m = re.match(r"(?:[A-Za-z-]+ )?(.{3,60}?) (?:with|bringing|in) ", summary)
    latest = titles[0] if titles else (m[1] if m else full_text.split("\n")[0][:80])
    return latest, " ".join(titles) or latest


# --------------------------------------------------------------------------- job description
_PREFERRED = re.compile(r"(?i)\b(?:nice[- ]to[- ]haves?|preferred|bonus|desirable|desired|good to have|a plus|pluses)\b")
_HEADING = re.compile(r"(?i)^(?:about|responsibilit|requirement|required|qualification|basic|minimum|"
                      r"what (?:you|we|will)|career level|typical|problem|autonomy|working|physical|salary|pay |additional|skills|benefits|compensation|our |why |key |job |duties|education|experience$)")
_BOILERPLATE = re.compile(r"(?i)equal (?:employment )?opportunit|race, colou?r|sexual orientation|"
                          r"401\s?\(?k\)?|dental|paid time off|reasonable accommodation|veteran status|"
                          r"salary|pay range|base pay|monetary compensation|compensation will|^\s*compensation\s*:?\s*$|"
                          r"fair compensation|\$\s?\d{2,3},\d{3}|recruit(?:ment|ing) (?:team|process|agenc)|recruitment/posting")


def split_jd(jd: str):
    """Split a job description into (required text, preferred text); drop legal boilerplate."""
    required, preferred, in_preferred = [], [], False
    for line in jd.split("\n"):
        s = line.strip().rstrip(":")
        if _BOILERPLATE.search(s):
            continue
        is_heading = 0 < len(s) <= 60 and not s.endswith(".")
        if is_heading and _PREFERRED.search(s) and not _HEADING.match(s.replace("Preferred ", "x ")):
            in_preferred = True
            preferred.append(line)
            continue
        if is_heading and _HEADING.match(s):
            in_preferred = False
        if in_preferred or (_PREFERRED.search(s) and len(s) > 60):
            preferred.append(line)       # a single "... is a plus" sentence
        else:
            required.append(line)
    return "\n".join(required), "\n".join(preferred)


# --------------------------------------------------------------------------- public parsers
@lru_cache(maxsize=20000)
def parse_resume(text: str, as_of=None) -> dict:
    cleaned = clean_text(text)
    safe = remove_identity_lines(remove_pii(cleaned))
    sections = split_resume(safe)
    years, source = resume_experience_years(sections, as_of)
    level, detail = resume_education(sections, safe)
    latest, all_titles = resume_titles(sections, safe)
    seniority = seniority_from_title(latest)
    if seniority is None and years is not None:
        seniority = 0 if years <= 2 else 1 if years <= 5 else 2 if years <= 10 else 3
    return {
        "skills": frozenset(extract_skills(safe)),
        "experience_years": years,
        "experience_source": source,
        "education_level": level,
        "education": detail,
        "fields": frozenset(study_fields(sections.get("education", ""))),
        "certifications": tuple(extract_certifications(safe)),
        "latest_title": latest,
        "all_titles": all_titles,
        "seniority": seniority,
        "text": safe,
        "has_experience_section": "experience" in sections,
    }


@lru_cache(maxsize=20000)
def parse_jd(text: str) -> dict:
    cleaned = clean_text(text)
    required_text, preferred_text = split_jd(cleaned)
    title = jd_title(cleaned)
    required = extract_skills(required_text)
    preferred = extract_skills(preferred_text) - required
    years = required_experience_years(required_text)
    seniority = seniority_from_title(title)
    level_line = re.search(r"(?i)experience level\s*:\s*(entry|mid|senior|lead)", cleaned)
    if level_line:
        seniority = ["entry", "mid", "senior", "lead"].index(level_line[1].lower())
    if seniority is None and years is not None:
        seniority = 0 if years <= 1 else 1 if years <= 4 else 2 if years <= 8 else 3
    degree_lines = "\n".join(l for l in required_text.split("\n") if _degree_levels(l))
    return {
        "title": title,
        "required_skills": frozenset(required),
        "preferred_skills": frozenset(preferred),
        "experience_years": years,
        "education_level": required_education(required_text),
        "fields": frozenset(study_fields(degree_lines)),
        "certifications": tuple(extract_certifications(cleaned)),
        "seniority": seniority,
        "text": required_text + "\n" + preferred_text,
        "required_text": required_text,
    }
