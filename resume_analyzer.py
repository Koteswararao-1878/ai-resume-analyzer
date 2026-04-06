import fitz  # PyMuPDF
import math
import re
from collections import Counter

# Function to extract text from a PDF resume using PyMuPDF
def extract_text_from_pdf(pdf_path):
    try:
        # Open the PDF file
        document = fitz.open(pdf_path)
        text = ""

        # Iterate through each page and extract text
        for page_num in range(document.page_count):
            page = document.load_page(page_num)
            text += page.get_text()

        return text
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return None


def extract_skills_from_text(text, skills_keywords=None):
    """Extract matching skill keywords from resume or job description text."""
    if not text:
        return []

    if skills_keywords is None:
        skills_keywords = [
            "python", "java", "c++", "c#", "javascript", "typescript", "react", "angular",
            "node.js", "node", "django", "flask", "sql", "postgresql", "mysql", "mongodb",
            "aws", "azure", "gcp", "docker", "kubernetes", "ci/cd", "git", "linux",
            "machine learning", "data science", "nlp", "pandas", "numpy", "tensorflow",
            "pytorch", "rest api", "api", "microservices", "agile", "scrum", "jira"
        ]

    lower_text = text.lower()
    found_skills = set()

    for skill in skills_keywords:
        normalized_skill = skill.lower()
        # Use word boundaries for single words and normal substring matching for phrases.
        pattern = r"\b" + re.escape(normalized_skill) + r"\b"
        if re.search(pattern, lower_text):
            found_skills.add(skill)

    return sorted(found_skills)


def tokenize_text(text):
    """Convert text to normalized tokens for cosine similarity."""
    if not text:
        return []
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    tokens = [token for token in cleaned.split() if len(token) > 1]
    return tokens


def cosine_similarity(text_a, text_b):
    """Compute cosine similarity between two pieces of text."""
    tokens_a = tokenize_text(text_a)
    tokens_b = tokenize_text(text_b)

    if not tokens_a or not tokens_b:
        return 0.0

    freq_a = Counter(tokens_a)
    freq_b = Counter(tokens_b)

    all_terms = set(freq_a) | set(freq_b)
    dot_product = sum(freq_a[term] * freq_b[term] for term in all_terms)
    norm_a = math.sqrt(sum(value * value for value in freq_a.values()))
    norm_b = math.sqrt(sum(value * value for value in freq_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def compare_resume_to_job_description(resume_text, job_description_text):
    """Return cosine similarity score between resume text and job description."""
    return cosine_similarity(resume_text, job_description_text)


def score_resume_job_match(resume_text, job_description_text, skills_keywords=None, text_weight=0.6, skills_weight=0.4):
    """Generate a match percentage between resume text and job description."""
    text_score = compare_resume_to_job_description(resume_text, job_description_text)
    resume_skills = set(extract_skills_from_text(resume_text, skills_keywords))
    job_skills = set(extract_skills_from_text(job_description_text, skills_keywords))

    skill_score = 0.0
    if job_skills:
        matched_skills = resume_skills & job_skills
        skill_score = len(matched_skills) / len(job_skills)

    combined_score = (text_weight * text_score) + (skills_weight * skill_score)
    return round(combined_score * 100, 2)


# Example usage
if __name__ == "__main__":
    pdf_path = "path_to_resume.pdf"  # Replace with your PDF file path
    resume_text = extract_text_from_pdf(pdf_path)
    sample_job_description = (
        "We are looking for a software engineer with experience in Python, Django, AWS, "
        "REST API development, and agile methodologies."
    )

    if resume_text:
        print("Extracted Text from Resume:")
        print(resume_text)

        skills = extract_skills_from_text(resume_text)
        similarity = compare_resume_to_job_description(resume_text, sample_job_description)
        score = score_resume_job_match(resume_text, sample_job_description)

        print("\nDetected skills:", skills)
        print(f"Resume/Job similarity: {similarity:.4f}")
        print(f"Match percentage: {score}%")
