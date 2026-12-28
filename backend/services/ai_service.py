import os
import json
import re
import asyncio
import logging
from openai import AsyncOpenAI
from typing import Dict, Any, List, Optional
from schemas import ResumeData, JobDescription
from services.bullet_framework import BulletFramework

# PERMANENT SOLUTION: Import from bulletproof env loader
from env_loader import get_api_key, is_ai_enabled, get_ai_status

logger = logging.getLogger(__name__)


# A month name (or abbreviation) and year, e.g. "Jan 2020", "Sept. 2019".
# Matching any capitalised word here read "Engineer 2017" as a start date.
MONTH_YEAR = (
    r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|'
    r'Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
    r'\.?\s*\d{4}\b'
)
COMMON_TOOLS = {
    'python', 'go', 'c', 'c++', 'c#', 'java', 'javascript', 'typescript', 'rust', 'r',
    'ruby', 'swift', 'kotlin', 'sql', 'react', 'react native', 'node.js', 'next.js',
    'aws', 'azure', 'google cloud', 'google cloud platform', 'docker', 'kubernetes',
}
SKILL_HEADINGS = {"skills", "technical skills", "core skills"}
PROJECT_HEADINGS = {"projects", "selected projects", "personal projects", "academic projects"}
WORK_HEADINGS = {
    "experience", "professional experience", "work experience", "relevant experience",
    "volunteer experience", "professional background", "employment", "work history", "employment history",
}
CONTACT_HEADINGS = {
    "contact", "contact information", "contact details", "contact info", "personal details",
    "email", "phone", "linkedin", "website", "location", "address",
}
SECTION_BOUNDARIES = {
    "summary", "objective", "profile", "professional summary", *CONTACT_HEADINGS, *WORK_HEADINGS,
    "education", "certifications", "internships", "references", "additional information",
}
# Inline labels can also be skill groups ("Languages: Go") or project names ("Portfolio: Map").
STANDALONE_HEADINGS = {
    "portfolio", "leadership", "achievements", "training", "languages", "awards",
    "publications", "interests", "volunteering", "honors",
}
BODY_HEADINGS = (SECTION_BOUNDARIES - CONTACT_HEADINGS) | SKILL_HEADINGS | PROJECT_HEADINGS

US_LOCATION = re.compile(
    r"[A-Z][\w'.’-]*(?: [A-Z][\w'.’-]*)*,\s*"
    r'(?:AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|'
    r'MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY)(?: \d{5})?'
)


CONTACT_LABEL = (
    r"(?:(?:home|work|office|personal|business|primary|secondary|cell|mobile)[^\S\r\n]+)?"
    r"(?:github|linkedin|e-?mail|website|portfolio|phone|cell|mobile|telephone|tel|contact|location)"
    r"(?:[^\S\r\n]+(?:address|number|no\.?|profile|link|url|page|details|info(?:rmation)?))?"
)


class AIService:
    """AI Service using OpenRouter API for resume parsing and enhancement.
    
    PERMANENT SOLUTION: Uses env_loader module for bulletproof API key loading.
    Works on: Localhost (.env), Vercel (env vars), Docker, any deployment.
    """
    
    def __init__(self):
        # BULLETPROOF: Get API key from permanent env loader
        self.api_key = get_api_key()
        self.base_url = "https://openrouter.ai/api/v1"
        self.is_configured = is_ai_enabled()
        
        if self.is_configured:
            try:
                self.client = AsyncOpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key,
                    timeout=60.0,
                    default_headers={
                        "HTTP-Referer": "https://ai-job-helper-steel.vercel.app",
                        "X-Title": "CareerAgentPro",
                    }
                )
                logger.info(f"✅ OpenRouter API configured - Mode: {os.getenv('AI_MODEL_TIER', 'free')}")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {str(e)}")
                self.client = None
                self.is_configured = False
        else:
            self.client = None
            logger.info("ℹ️ Running in local mode - using smart regex parsing")
            
        # Model selection: Prepare Free first
        self.free_model = "google/gemini-2.0-flash-exp:free"
        self.premium_model = "qwen/qwen-2.5-coder-32b-instruct"
        self.model = self.premium_model if os.getenv("AI_MODEL_TIER") == "premium" else self.free_model

    async def get_completion(
        self,
        prompt: str,
        system_prompt: str = "You are a professional career coach.",
        temperature: float = 0.1
    ) -> str:
        """Get AI completion from OpenRouter with enhanced error handling."""
        if not self.is_configured or not self.client:
            return '{"error": "API not configured"}'
            
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content or ""
        except Exception:
            logger.exception("AI API request failed")
            return '{"error": "API request failed"}'

    async def stream_completion(
        self,
        prompt: str,
        system_prompt: str = "You are a professional career coach.",
        temperature: float = 0.1
    ):
        """Stream AI completion from OpenRouter."""
        if not self.is_configured or not self.client:
            yield '{"error": "API not configured"}'
            return

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                stream=True
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
        except Exception:
            logger.exception("AI Streaming failed")
            yield '{"error": "API request failed"}'

    async def enhance_resume(self, resume: ResumeData, job: JobDescription) -> Dict[str, Any]:
        """
        Comprehensive ATS-style resume analysis with real scoring and section-by-section improvements.
        
        Scoring factors (weighted):
        - Skills Match: 30% (keyword matching)
        - Experience Relevance: 25% (role + description keywords)
        - Keyword Density: 20% (job description terms in resume)
        - Education: 10%
        - Format Quality: 15% (completeness of sections)
        """
        
        # ============ REAL ATS SCORING ============
        scores = {
            "skills_match": 0,
            "experience_relevance": 0,
            "keyword_density": 0,
            "education": 0,
            "format_quality": 0,
        }
        
        # 1. Skills Match (30%)
        resume_skills = set(s.lower().strip() for s in (resume.skills or []))
        job_skills = set(s.lower().strip() for s in (job.skills or []))
        job_requirements = set()
        for req in (job.requirements or []):
            words = re.findall(r'\b[a-zA-Z+#]+\b', req.lower())
            job_requirements.update(words)
        
        all_job_keywords = job_skills.union(job_requirements)
        if all_job_keywords:
            matched_skills = resume_skills.intersection(all_job_keywords)
            scores["skills_match"] = min(100, int((len(matched_skills) / max(len(job_skills), 1)) * 100))
        else:
            scores["skills_match"] = 50  # Default if no job skills
        
        # 2. Experience Relevance (25%)
        experience_text = " ".join([
            f"{exp.get('role', '')} {exp.get('description', '')} {exp.get('company', '')}"
            for exp in (resume.experience or [])
        ]).lower()
        
        job_title_words = set(re.findall(r'\b[a-z]+\b', (job.title or "").lower()))
        job_desc_words = set(re.findall(r'\b[a-z]{4,}\b', (job.description or "").lower()))
        important_job_words = job_title_words.union(job_desc_words) - {'the', 'and', 'with', 'for', 'that', 'this', 'from'}
        
        if important_job_words and experience_text:
            matched_exp = sum(1 for word in important_job_words if word in experience_text)
            scores["experience_relevance"] = min(100, int((matched_exp / max(len(important_job_words), 1)) * 150))
        else:
            scores["experience_relevance"] = 30 if resume.experience else 0
        
        # 3. Keyword Density (20%)
        full_resume_text = f"{resume.summary or ''} {experience_text} {' '.join(resume.skills or [])}".lower()
        if job_skills:
            keyword_hits = sum(1 for skill in job_skills if skill in full_resume_text)
            scores["keyword_density"] = min(100, int((keyword_hits / len(job_skills)) * 100))
        else:
            scores["keyword_density"] = 50
        
        # 4. Education Score (10%)
        if resume.education and len(resume.education) > 0:
            scores["education"] = 80
            # Bonus for degree keywords
            edu_text = " ".join([f"{e.get('degree', '')} {e.get('institution', '')}" for e in resume.education]).lower()
            if any(kw in edu_text for kw in ['bachelor', 'master', 'phd', 'computer', 'engineering', 'science']):
                scores["education"] = 100
        else:
            scores["education"] = 20
        
        # 5. Format Quality (15%)
        format_checks = [
            bool(resume.name),
            bool(resume.email),
            bool(resume.phone),
            bool(resume.summary and len(resume.summary) > 50),
            len(resume.skills or []) >= 5,
            len(resume.experience or []) >= 1,
            len(resume.education or []) >= 1,
            len(resume.projects or []) >= 1,
            len(resume.certifications or []) >= 1,
        ]
        scores["format_quality"] = int((sum(format_checks) / len(format_checks)) * 100)
        
        # Calculate weighted ATS score
        ats_score = int(
            scores["skills_match"] * 0.30 +
            scores["experience_relevance"] * 0.25 +
            scores["keyword_density"] * 0.20 +
            scores["education"] * 0.10 +
            scores["format_quality"] * 0.15
        )
        ats_score = min(100, max(0, ats_score))
        
        # ============ SECTION-BY-SECTION IMPROVEMENTS ============
        section_improvements = {
            "summary": {
                "current": resume.summary or "",
                "issues": [],
                "suggested": "",
                "tips": [],
            },
            "experience": {
                "items": [],
                "general_tips": [],
            },
            "skills": {
                "matched": list(resume_skills.intersection(job_skills)) if job_skills else [],
                "missing": list(job_skills - resume_skills) if job_skills else [],
                "suggested_additions": [],
            },
            "projects": {
                "tips": [],
                "suggested": [],
            },
            "certifications": {
                "tips": [],
            }
        }
        
        # Summary improvements
        if not resume.summary:
            section_improvements["summary"]["issues"].append("Missing professional summary")
            section_improvements["summary"]["tips"].append("Add a 2-3 sentence summary highlighting your key strengths")
        elif len(resume.summary) < 100:
            section_improvements["summary"]["issues"].append("Summary is too short")
            section_improvements["summary"]["tips"].append("Expand your summary to 100-200 characters")
        
        if job.title and resume.summary and job.title.lower() not in resume.summary.lower():
            section_improvements["summary"]["tips"].append(f"Mention '{job.title}' in your summary")
        
        # Generate tailored summary
        if job.title:
            section_improvements["summary"]["suggested"] = f"Results-driven professional with expertise in {', '.join(list(resume_skills)[:3]) if resume_skills else 'relevant technologies'}. Seeking {job.title} role at {job.company or 'a leading company'} where I can leverage my experience to drive impact. {resume.summary[:200] if resume.summary else ''}"
        
        # Experience improvements
        for i, exp in enumerate(resume.experience or []):
            exp_analysis = {
                "original": exp,
                "issues": [],
                "suggested_bullets": [],
            }
            desc = exp.get("description", "")
            if len(desc) < 50:
                exp_analysis["issues"].append("Description too brief - add more details")
            if not any(char.isdigit() for char in desc):
                exp_analysis["issues"].append("Add quantified achievements (numbers, percentages, metrics)")
                exp_analysis["suggested_bullets"].append(f"• Led initiatives resulting in X% improvement in key metrics")
            if not any(action in desc.lower() for action in ['developed', 'led', 'managed', 'created', 'implemented', 'designed', 'built']):
                exp_analysis["issues"].append("Use strong action verbs (Led, Developed, Implemented, etc.)")
            
            # Suggest improved bullets based on job
            if job_skills:
                relevant = [s for s in job_skills if s not in desc.lower()][:2]
                if relevant:
                    exp_analysis["suggested_bullets"].append(f"• Utilized {', '.join(relevant)} to deliver solutions")
            
            section_improvements["experience"]["items"].append(exp_analysis)
        
        section_improvements["experience"]["general_tips"] = [
            "Start each bullet with an action verb",
            "Include metrics: numbers, percentages, dollar amounts",
            "Focus on impact and results, not just duties",
            f"Incorporate keywords: {', '.join(list(job_skills)[:5])}" if job_skills else "Add relevant technical keywords",
        ]
        
        # Skills suggestions
        section_improvements["skills"]["suggested_additions"] = list(job_skills - resume_skills)[:10] if job_skills else []
        
        if not resume.projects or len(resume.projects) == 0:
            section_improvements["projects"]["tips"].append("Add 2-3 relevant projects showcasing your skills")
        section_improvements["projects"]["tips"].append(f"Include projects using: {', '.join(list(job_skills)[:3])}" if job_skills else "Add projects with relevant technologies")
        
        # Certifications suggestions
        if not resume.certifications or len(resume.certifications) == 0:
             section_improvements["certifications"]["tips"].append("Add relevant certifications to validate your expertise")
        
        # ============ BUILD RESPONSE ============
        response = {
            "ats_score": ats_score,
            "score_breakdown": scores,
            "score": ats_score,  # Legacy support
            "feedback": self._generate_feedback(scores, ats_score),
            "tailored_summary": section_improvements["summary"]["suggested"],
            "section_improvements": section_improvements,
            "suggestions": self._generate_actionable_suggestions(section_improvements, job),
            "enhanced_resume": resume.dict(),
        }
        
        # Use AI if configured for even better suggestions
        if self.is_configured:
            try:
                ai_improvements = await self._get_ai_improvements(resume, job, section_improvements)
                if ai_improvements:
                    response["section_improvements"]["summary"]["suggested"] = ai_improvements.get("summary", response["tailored_summary"])
                    response["tailored_summary"] = ai_improvements.get("summary", response["tailored_summary"])
                    if ai_improvements.get("experience_bullets"):
                        for i, bullets in enumerate(ai_improvements["experience_bullets"]):
                            if i < len(response["section_improvements"]["experience"]["items"]):
                                response["section_improvements"]["experience"]["items"][i]["ai_suggested_bullets"] = bullets
            except Exception as e:
                logger.warning(f"AI improvements failed, using local analysis: {str(e)}")
                pass  # Use local analysis
        
        return response
    
    def _generate_feedback(self, scores: dict, total: int) -> str:
        """Generate human-readable feedback based on scores."""
        feedback = []
        if scores["skills_match"] >= 70:
            feedback.append("✓ Strong skills alignment")
        elif scores["skills_match"] >= 40:
            feedback.append("⚠ Moderate skills match - add more keywords")
        else:
            feedback.append("✗ Low skills match - update your skills section")
        
        if scores["experience_relevance"] >= 60:
            feedback.append("✓ Relevant experience detected")
        else:
            feedback.append("⚠ Tailor experience descriptions to the job")
        
        if scores["format_quality"] < 70:
            feedback.append("⚠ Complete all profile sections")
        
        return " | ".join(feedback)
    
    def _generate_actionable_suggestions(self, improvements: dict, job: JobDescription) -> List[str]:
        """Generate a list of actionable suggestions."""
        suggestions = []
        
        if improvements["skills"]["missing"]:
            suggestions.append(f"Add these skills: {', '.join(improvements['skills']['missing'][:5])}")
        
        if improvements["summary"]["issues"]:
            suggestions.append(improvements["summary"]["issues"][0])
        
        for item in improvements["experience"]["items"][:2]:
            if item["issues"]:
                suggestions.append(f"Experience: {item['issues'][0]}")
        
        suggestions.append("Quantify 2-3 achievements with specific metrics")
        
        if job.company:
            suggestions.append(f"Research {job.company} and customize your cover letter")
        
        return suggestions[:6]
    
    async def _get_ai_improvements(self, resume: ResumeData, job: JobDescription, current_improvements: dict) -> dict:
        """Use AI to generate enhanced improvements."""
        prompt = f"""As an expert career coach and ATS optimization specialist, improve this resume for the job:

JOB: {job.title} at {job.company}
Required Skills: {', '.join(job.skills[:10]) if job.skills else 'See description'}
Key Requirements: {job.description[:500] if job.description else 'N/A'}

CANDIDATE PROFILE:
- Current Summary: {resume.summary[:300] if resume.summary else 'None'}
- Skills: {', '.join(resume.skills[:15]) if resume.skills else 'None'}
- Experience: {len(resume.experience or [])} positions

Generate JSON with:
1. "summary": A powerful 2-3 sentence professional summary tailored for this exact role (include keywords: {', '.join((job.skills or [])[:5])})
2. "experience_bullets": Array of arrays - for each experience, provide 2-3 impactful bullet points with metrics

Return ONLY valid JSON, no explanation."""

        response = await self.get_completion(prompt, "You are an expert resume writer. Return valid JSON only.")
        
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
        
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            logger.warning("Failed to parse AI improvements JSON")
            return {}

    async def generate_cover_letter(self, resume: ResumeData, job: JobDescription, template_type: str) -> str:
        """Generate cover letter using Apply-Pilot style constraints."""
        name = resume.name or "Applicant"
        title = job.title or "the position"
        company = job.company or "your company"
        skills = resume.skills or []

        if self.is_configured and self.client:
            prompt = f"""
Write a 4-paragraph cover letter for a {title} role at {company}.
Constraints:
- 8-12 lines total
- 150-200 words
- No formal headers beyond the letter itself
- Minimalist, professional tone
- 4 paragraphs: Hook, Value, Alignment, CTA

Use these candidate details:
- Summary: {resume.summary or "N/A"}
- Skills: {", ".join(skills[:6]) if skills else "N/A"}
- Experience: {resume.experience[0].get("role", "") if resume.experience else ""}

Return ONLY the letter with blank lines between paragraphs.
"""
            response = await self.get_completion(prompt, "You are an expert cover letter writer.")
            cleaned = self._strip_fences(response).strip()
            if cleaned:
                return cleaned

        return self._build_cover_letter_fallback(resume, job, name, title, company)

    def _build_cover_letter_fallback(
        self,
        resume: ResumeData,
        job: JobDescription,
        name: str,
        title: str,
        company: str
    ) -> str:
        """Local fallback cover letter with Apply-Pilot constraints."""
        skills = resume.skills or []
        top_skills = ", ".join(skills[:3]) if skills else "product strategy, stakeholder alignment, and execution"
        role = resume.experience[0].get("role") if resume.experience else "a recent role"
        recent_company = resume.experience[0].get("company") if resume.experience else "a previous company"
        focus = self._infer_focus(job)
        hook_skill = ", ".join(skills[:2]) if len(skills) >= 2 else "customer outcomes and operational excellence"
        highlight = resume.summary or "delivering measurable outcomes across cross-functional teams"

        line1 = f"I was excited to see the {title} opening at {company}, especially your focus on {hook_skill}."
        line2 = (
            "The role's emphasis on measurable impact mirrors how I approach product work: "
            "clarify the problem, test quickly, and deliver outcomes."
        )
        line3 = f"In my recent role as {role} at {recent_company}, I focused on {highlight}."
        line4 = (
            "That experience sharpened my ability to translate ambiguous problems into roadmaps, "
            "align stakeholders, and deliver with clear metrics."
        )
        line5 = (
            f"I bring strengths in {top_skills} and a bias for experimentation, "
            "customer-driven decisions, and cross-functional alignment."
        )
        line6 = "I am comfortable partnering with engineering and design to ship iteratively while balancing strategy."
        line7 = f"I'd welcome the chance to discuss how I can help {company} build and scale {focus}."
        line8 = "If helpful, I'm available for a quick call and can share concrete examples of the results I've delivered."

        paragraphs = [
            f"{line1}\n{line2}",
            f"{line3}\n{line4}",
            f"{line5}\n{line6}",
            f"{line7}\n{line8}\nBest regards,\n{name}"
        ]
        return "\n\n".join(paragraphs)

    def _infer_focus(self, job: JobDescription) -> str:
        """Infer a short focus area for CTA."""
        for source in [job.about_company, job.about_job, job.description]:
            if source:
                words = source.split()
                if len(words) >= 4:
                    return " ".join(words[:4]).rstrip(".")
        return "customer experiences"

    @staticmethod
    def _strip_fences(content: str) -> str:
        if "```" in content:
            inner = content.split("```")[1]
            # Drop only the opening language tag (json, text, ...), never the word in the body.
            return re.sub(r"^[ \t]*(?:(?:json|text|plaintext|markdown|md|html|yaml|xml)[ \t]*\r?\n|json[ \t]*(?=[{\[]))", "", inner, count=1, flags=re.I).strip()
        return content

    async def generate_communication(self, resume: ResumeData, job: JobDescription, comm_type: str) -> str:
        """Generate communication (email/LinkedIn message)."""
        name = resume.name or "Applicant"
        title = job.title or "the position"
        company = job.company or "your company"
        
        templates = {
            "email": f"""Subject: Application for {title}

Dear Hiring Manager,

I am writing to express my interest in {title} at {company}.

{resume.summary or "I have the skills and experience needed for this role."}

I would welcome the opportunity to discuss my qualifications.

Best regards,
{name}""",
            
            "linkedin_message": f"Hi! I'm interested in {title} at {company}. Would love to connect and learn more about the team!",
            
            "follow_up": f"""Subject: Following Up - {title} Application

Dear Hiring Manager,

I wanted to follow up on my application for {title} at {company}.

I remain very interested in this opportunity and am happy to provide additional information.

Best regards,
{name}"""
        }
        
        return templates.get(comm_type, templates["email"])

    def _extract_section(self, text: str, section_names: List[str], next_sections: List[str]) -> str:
        """Extract a section from resume text based on section headers."""
        pattern_start = '|'.join(section_names)
        pattern_end = '|'.join(next_sections)
        
        match = re.search(
            rf'(?:{pattern_start})\s*\n(.*?)(?=(?:{pattern_end})\s*\n|$)',
            text, re.I | re.DOTALL
        )
        return match.group(1).strip() if match else ""

    def _parse_experience(self, text: str) -> List[Dict[str, str]]:
        """Parse work experience entries from text."""
        experiences = []
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        current_exp = None
        bullets = []
        
        for i, line in enumerate(lines):
            date_match = re.search(
                rf'({MONTH_YEAR}|(?:19|20)\d{{2}})\s*[–\-to]+\s*({MONTH_YEAR}|(?:19|20)\d{{2}}|Present|Current|Now)',
                line, re.I
            )
            
            if date_match:
                if current_exp and (current_exp["company"] or current_exp["role"]):
                    current_exp["description"] = " | ".join(bullets[:5])
                    experiences.append(current_exp)
                
                current_exp = {"company": "", "role": "", "duration": "", "location": "", "description": ""}
                current_exp["duration"] = f"{date_match.group(1)} - {date_match.group(2)}"
                
                role_text = line[:date_match.start()].strip()
                if role_text:
                    current_exp["role"] = role_text.rstrip(' -–|,')
                
                if i > 0:
                    prev_line = lines[i-1].strip()
                    if not prev_line.startswith(('•', '-', '○', '*')) and \
                       not any(h in prev_line.lower() for h in ['experience', 'employment', 'work history']):
                        loc_match = re.search(r',?\s*([A-Z][a-zA-Z\s]+,?\s*[A-Z]{2}|Remote|Hybrid)$', prev_line)
                        if loc_match:
                            current_exp["company"] = prev_line[:loc_match.start()].strip().rstrip(',')
                            current_exp["location"] = loc_match.group(1).strip()
                        else:
                            current_exp["company"] = prev_line
                
                bullets = []
            elif current_exp is not None:
                if line.startswith(('•', '-', '○', '*', '►')) or re.match(r'^\d+\.', line):
                    clean_line = re.sub(r'^[•\-○*►\d.]+\s*', '', line)
                    if len(clean_line) > 15:
                        bullets.append(clean_line)
        
        if current_exp and (current_exp["company"] or current_exp["role"]):
            current_exp["description"] = " | ".join(bullets[:5])
            experiences.append(current_exp)
        
        return experiences

    def _parse_education(self, text: str) -> List[Dict[str, str]]:
        """Parse education entries from text."""
        education = []
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        
        i = 0
        while i < len(lines):
            line = lines[i]
            edu = {"institution": "", "degree": "", "graduation_year": "", "gpa": ""}
            
            is_institution = any(kw in line.lower() for kw in [
                'university', 'college', 'institute', 'school', 'academy', 'polytechnic'
            ])
            
            has_degree = bool(re.search(
                r"(Bachelor|Master|Ph\.?D|B\.?S\.?|M\.?S\.?|B\.?A\.?|M\.?A\.?|B\.?E\.?|M\.?E\.?|B\.?Tech|M\.?Tech|MBA|Associate)",
                line, re.I
            ))
            
            if is_institution or has_degree:
                if is_institution:
                    inst_match = re.match(r'^(.+?(?:University|College|Institute|School|Academy))', line, re.I)
                    if inst_match:
                        edu["institution"] = inst_match.group(1).strip()
                    else:
                        edu["institution"] = line.split(',')[0].strip()
                
                degree_text = line
                if i + 1 < len(lines):
                    degree_text = line + " " + lines[i + 1]
                
                degree_match = re.search(
                    r"\b(Bachelor(?:'s)?|Master(?:'s)?|Ph\.?D\.?|B\.S\.?|M\.S\.?|B\.A\.?|M\.A\.?|B\.E\.?|M\.E\.?|B\.?Tech|M\.?Tech|MBA|Associate(?:'s)?)(?!\w)"
                    r"(?:\s+(of|in)\s+)?([A-Za-z\s]{3,40})?",
                    degree_text, re.I
                )
                if degree_match:
                    degree_type = degree_match.group(1)
                    connector = (degree_match.group(2) or "in").lower()
                    field = degree_match.group(3).strip() if degree_match.group(3) else ""
                    field = re.sub(r'\s*\d{4}.*$', '', field).strip()
                    field = re.split(r'\b(?:GPA|CGPA|expected|graduated|graduation|completed)\b', field, flags=re.I)[0].strip()
                    if field and len(field) > 2:
                        # Keep "Master of Science ...": the connector is part of the name.
                        edu["degree"] = f"{degree_type} {connector} {field}"
                    else:
                        edu["degree"] = degree_type

                year_match = re.search(r'(?:19|20)\d{2}', degree_text)
                if year_match:
                    edu["graduation_year"] = year_match.group()
                
                gpa_match = re.search(r'GPA[:\s]*(\d+\.?\d*)', degree_text, re.I)
                if gpa_match:
                    edu["gpa"] = gpa_match.group(1)
                
                if edu["institution"] or edu["degree"]:
                    education.append(edu)
                    i += 1
            
            i += 1
        
        return education

    def _parse_skills(self, text: str) -> List[str]:
        """Parse skills from skills section."""
        skills = []
        category = re.compile(r'(?:^|\s)(?:languages|frameworks|libraries|tools|platforms|databases|technologies)$', re.I)
        # Remove proficiency notes before their punctuation can create extra skills.
        text = text.translate(str.maketrans("（）：", "():"))
        text = re.sub(r'[;；，、؛،]', ',', text)

        def remove_note(note):
            # Keep a label attached to its colon, even across a wrapped note.
            if note.group("label_end"):
                return ":"
            return "\n" if "\n" in note[0] else ""

        text = re.sub(r'\((?:[^()]|\([^()]*\))*\)(?P<label_end>\s*:)?', remove_note, text)
        for group in re.split(r'[\n|•○]', text):
            # A colon ends a label, including nested labels. Walk back over
            # adjacent categories without consuming a skill in "Go, Tools:".
            labels = group.split(':')
            tokens = []
            for prefix in labels[:-1]:
                parts = [part.strip() for part in prefix.lstrip(' -').split(',')]
                if category.search(parts.pop()):
                    while parts and category.search(parts[-1]):
                        parts.pop()
                tokens.extend(parts)
            tokens.extend(labels[-1].split(','))
            for part in tokens:
                skill = part.strip().lstrip('- ').strip()
                skill = " ".join(skill.split())
                # Short names like Go, C, R and Qt are real skills; require a
                # letter in any script to exclude punctuation and numbers.
                if 0 < len(skill) < 40 and any(ch.isalpha() for ch in skill):
                    skills.append(skill)
        
        return list(dict.fromkeys(skills))[:25]

    @staticmethod
    def _project_metadata(tail: str, tools: set[str]) -> bool:
        """A divider alone cannot distinguish a subtitle from a stack."""
        text = tail.strip().rstrip('.,;:').strip()
        if not text:
            return True
        detail = " ".join(text.lstrip('|•, ').casefold().split())
        if detail in {'remote', 'hybrid', 'on-site'}:
            return True
        if re.match(r'(?:tech stack|stack|tools|technologies)\s*:', detail):
            return True
        if US_LOCATION.fullmatch(text.lstrip('|•, ')):
            return True
        if text.startswith(',') and re.fullmatch(r",\s*[A-Z][\w'.-]*(?: [A-Z][\w'.-]*)*", text):
            return True
        parts = [part.strip() for part in detail.split(',') if part.strip()]
        if len(parts) > 1:
            return text.startswith(('|', '•', ',')) or all(part in tools for part in parts)
        return text.startswith(('|', '•', ',')) and detail in tools

    @staticmethod
    def _plain_project_title(line: str, following: str) -> bool:
        """A standalone title must introduce its own list."""
        return (
            bool(line) and following.startswith(('○', '•', '-'))
            and ':' not in line and not line.endswith(('.', '!', '?'))
            and not US_LOCATION.fullmatch(line)
            and all(word[0].isupper() or word in {"of", "and", "for", "the"} for word in line.split())
        )

    def _parse_projects(self, text: str, skills: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Parse headings with dates or parenthesized technologies and their bullets."""
        projects = []
        lines = [line.strip() for line in text.splitlines() if line.strip() and line.strip().casefold() != 'remote']
        # A single unlabelled tool needs evidence beyond the divider. Include
        # the applicant's own skill names for technologies outside this list.
        tools = COMMON_TOOLS.copy()
        tools.update(" ".join(skill.casefold().split()) for skill in skills or [])
        year = r'(?:19|20)\d{2}\b'
        separator = r'\s*(?:[–—-]|\bto\b)\s*'
        end = rf'(?:{MONTH_YEAR}|{year}|(?:Present|Current|Now)\b|\d{{2}}\b(?!%))'
        date = re.compile(rf'(?P<start>{MONTH_YEAR}|(?<!\S){year})(?P<range>{separator}{end})?', re.I)
        markers = ('○', '•', '-')
        actions = {verb.casefold() for group in BulletFramework.ACTION_VERBS.values() for verb in group}
        actions.update({'used', 'compared', 'tracked', 'measured', 'studied'})
        descriptions = None
        for i, line in enumerate(lines):
            bullet = line.startswith(markers)
            name = re.sub(r'\([^)]+\)', '', line).strip()
            matches = list(date.finditer(name))
            if not bullet and not matches and '(' not in line and self._project_metadata(line, tools):
                continue
            # A separate dates/stack row belongs to the preceding heading.
            # A date-first subtitle such as "| Benchmark" is still a title.
            if not bullet and matches and matches[0].start() == 0 and '(' not in line:
                if self._project_metadata(name[matches[0].end():], tools):
                    continue
            # A tool version or an edition year can follow a complete date
            # range. Keep the range available even when it isn't the last date.
            span = next((m for m in reversed(matches) if m['range'] and not m['start'].isdigit()), None)
            title = name
            heading = '(' in line
            if span:
                before = name[:span.start()].rstrip().rstrip('|•').rstrip()
                after = name[span.end():].strip()
                # Test the lead-in before stripping dates, even if there
                # is nothing after the range ("Analyzed Jan 2020 to Feb 2021").
                lead = " ".join(before.split())
                subject, _, verb = lead.rpartition(' ')
                action, _, obj = lead.partition(' ')
                starts_action = action.casefold() in actions and (not obj or obj[0].islower())
                finite = verb in actions or verb in {
                    'covers', 'spans', 'uses', 'includes', 'contains', 'covered', 'included', 'contained',
                }
                introduces_dates = re.search(r'\b(?:from|between|during|spanned|covering)$', lead, re.I)
                prose = introduces_dates or starts_action or (subject and finite)
                if lead and (heading or not prose) and self._project_metadata(after, tools):
                    title = before
                    heading = True
                elif after and not prose and i + 1 < len(lines) and lines[i + 1].startswith(markers):
                    # Keep "Will County" as a title. A lowercase auxiliary
                    # can introduce any value, including a currency or percent.
                    clause = re.match(r"(?:will|won['’]t|(?:is|are|was|were|has|have|had)(?:n['’]t)?)\s+\S", after)
                    heading = heading or not (clause or name.endswith(('.', '!', '?')))

            # A title with an embedded range may still have a separate date
            # suffix, e.g. "Census Jan 2020 - Feb 2021 Trends (R) 2024".
            if heading and title == name and matches and matches[-1] is not span:
                last = matches[-1]
                before = name[:last.start()].rstrip(' |•')
                if before and self._project_metadata(name[last.end():], tools):
                    title = before

            action, _, obj = line.partition(' ')
            starts_action = action.casefold() in actions
            following = lines[i + 1] if i + 1 < len(lines) else ""
            if not bullet and not matches and not heading and self._plain_project_title(line, following):
                # Preserve an introductory action with a technology object
                # ("Used AWS"). Between bullet lists the title starts a new entry.
                # Match complete tool names at the start of a longer
                # phrase, including multiword names and applicant skills.
                phrase = " ".join(obj.casefold().split())
                introductory = descriptions == [] and starts_action and (
                    obj.partition(' ')[0].isupper()
                    or phrase in tools
                    or any(phrase.startswith(tool + " ") for tool in tools)
                )
                heading = not introductory

            if not bullet and heading and title:
                projects.append({"name": title, "description": "", "technologies": []})
                descriptions = []
            elif descriptions is not None:
                # A wrapped bullet can continue on a separate PDF line.
                # Keep explicit prose, but stop at an unknown heading.
                continuation = line[0].islower() and not bullet and not span
                detail = re.match(r'(?:summary|objective|profile):', line, re.I)
                sentence = line.endswith(('.', '!', '?')) or starts_action
                if continuation and descriptions:
                    descriptions[-1] += " " + line
                elif len(descriptions) >= 3 or not (bullet or span or detail or sentence or continuation):
                    descriptions = None
                    continue
                else:
                    descriptions.append(line[1:].strip() if bullet else line)
                projects[-1]["description"] = " | ".join(descriptions)

        return projects

    def _offline_resume_sections(self, text: str) -> Dict[str, list]:
        """Keep local recovery within explicitly labelled sections."""
        sections = {key: [] for key in ("skills", "projects", "experience", "education", "certifications")}
        active = None
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for index, line in enumerate(lines):
            # DOCX extraction joins table cells with " | ". Only consume the
            # first separator for a known heading, preserving lists and titles.
            parts = re.split(r":(?: +\| )?| \| ", line.strip(), maxsplit=1)
            label = " ".join(parts[0].casefold().split())
            content = parts[1] if len(parts) > 1 else ""
            if label in SKILL_HEADINGS:
                active = "skills"
            elif label in PROJECT_HEADINGS:
                active = "projects"
            elif label in WORK_HEADINGS:
                active = "experience"
            elif label in {"education", "certifications"}:
                active = label
            elif active == "projects" and label in {"summary", "objective", "profile"} and content.strip():
                # A labelled project can stand alone. A project note must
                # lead into a bullet or another heading, not a new section.
                following = lines[index + 1] if index + 1 < len(lines) else ""
                next_label = re.split(r":| \| ", following, maxsplit=1)[0].strip().casefold()
                labelled_title = "(" in content or re.search(MONTH_YEAR, content, re.I)
                after = lines[index + 2] if index + 2 < len(lines) else ""
                next_project = (
                    "(" in following or re.search(MONTH_YEAR, following, re.I)
                    or self._plain_project_title(following, after)
                )
                labelled_next = next_label in {"summary", "objective", "profile"} and next_project
                note = (
                    sections["projects"] and not sections["projects"][-1].startswith(("•", "○", "-"))
                    and (next_label not in SECTION_BOUNDARIES or labelled_next)
                    and (following.startswith(("•", "○", "-")) or next_project)
                )
                if labelled_title or note:
                    content = line
                else:
                    active = None
            elif label in SECTION_BOUNDARIES or (label in STANDALONE_HEADINGS and not content.strip()):
                active = None
            else:
                content = line
            if active == "skills" and (
                re.search(r'(?:https?://|www\.|[\w.+-]@[\w.-]+\.)', content, re.I)
                or US_LOCATION.fullmatch(content.strip())
            ):
                active = None
            if active and content.strip():
                sections[active].append(content.strip())

        skills = self._parse_skills("\n".join(sections["skills"]))
        return {
            "skills": skills,
            "projects": self._parse_projects("\n".join(sections["projects"]), skills),
            "experience": self._parse_experience("\n".join(sections["experience"])),
            "education": self._parse_education("\n".join(sections["education"])),
            "certifications": [line.lstrip("•○*- ") for line in sections["certifications"] if line.lstrip("•○*- ")],
        }

    def _resume_fields(self, data: Any, text: str) -> Dict[str, Any]:
        """Keep usable profile fields without forwarding provider status or malformed entries."""
        if not isinstance(data, dict) or data.get("error") or str(data.get("status")).lower() in {
            "error", "failed", "failure", "partial", "incomplete",
        }:
            raise ValueError("Provider did not complete resume extraction")

        def strings(items):
            return [item for item in items if isinstance(item, str) and item.strip()]

        scalars = {"name", "jobTitle", "title", "email", "phone", "location", "linkedin", "github", "website", "portfolio", "summary"}
        records = {
            "projects": {"name", "description", "url", "link", "technologies"},
            "experience": {"company", "role", "title", "location", "duration", "description", "start_date", "end_date"},
            "education": {"institution", "school", "degree", "field", "major", "graduation_year", "year", "gpa"},
        }
        aliases = {"startDate": "start_date", "endDate": "end_date"}
        fields = {}
        for key, value in data.items():
            if key in scalars and isinstance(value, str) and value.strip():
                fields[key] = value
            elif key in {"skills", "certifications"} and isinstance(value, list):
                fields[key] = strings(value)
            elif key in records and isinstance(value, list):
                rows = []
                for item in value:
                    if key == "projects" and isinstance(item, str) and item.strip():
                        rows.append(item)
                        continue
                    if not isinstance(item, dict):
                        continue
                    row = {}
                    for field, entry in item.items():
                        field = aliases.get(field, field)
                        if field not in records[key]:
                            continue
                        if field == "technologies":
                            if isinstance(entry, list):
                                row[field] = strings(entry)
                        elif isinstance(entry, str):
                            row[field] = entry if entry.strip() else ""
                        elif field in {"graduation_year", "year", "gpa"} and type(entry) in (int, float):
                            row[field] = str(entry)
                    if any(row.values()):
                        rows.append(row)
                fields[key] = rows
        if not any(fields.values()):
            raise ValueError("No usable resume data")
        # Preserve explicit empty lists. A missing section or one whose
        # entries were all invalid can still be recovered from the upload.
        recoverable = ("skills", "projects", "experience", "education", "certifications")
        missing = [key for key in recoverable if not fields.get(key) and data.get(key) != []]
        if missing:
            local = self._offline_resume_sections(text)
            for key in missing:
                fields[key] = local[key]
        if "title" in fields:
            fields.setdefault("jobTitle", fields.pop("title"))
        return fields

    @staticmethod
    def _header_name(lines: List[str]) -> str:
        """Look for the name in contact cells before the résumé body."""
        # A label may occupy its own table cell or follow the name in
        # the same cell. Strip the whole label, including its modifiers.
        contact_value = re.compile(
            r"(?:^|\s)(?:https?://|www\.|github\.com/|linkedin\.com/|\S+@\S+|\+?\d[\d ().-]{6,})", re.I,
        )
        contact_label = re.compile(r"(?:^|\s)" + CONTACT_LABEL + "$", re.I)
        labels = CONTACT_HEADINGS | {"full name", "name"}
        for line in lines[:8]:
            heading = " ".join(re.split(r"[:|]", line, maxsplit=1)[0].casefold().split())
            if heading in BODY_HEADINGS or line.casefold() in STANDALONE_HEADINGS:
                break
            if heading in STANDALONE_HEADINGS and heading != "portfolio":
                # An inline group such as "Languages: English | Marathi"
                # can precede the name. Its values are not name candidates.
                continue
            for cell in re.split(r"[|•·\t]", line):
                value = re.sub(r"^(?:full )?name\s*:\s*", "", cell.strip(), flags=re.I)
                prefix = contact_value.split(value, maxsplit=1)[0].split(":", 1)[0].strip(" ,–—-#")
                candidate = contact_label.sub("", prefix).strip(" ,–—-")
                if not candidate or candidate.casefold() in labels or US_LOCATION.fullmatch(candidate):
                    continue
                if len(candidate) > 3 and not any(c.isdigit() for c in candidate[:5]):
                    if not any(skip in candidate.lower() for skip in ['summary', 'skills', 'experience', 'resume', 'cv']):
                        return candidate
        return ""

    @staticmethod
    def _profile_handle(text: str, network: str) -> str:
        """Read a direct profile URL or a labelled handle, never a repository path."""
        path = (
            r"(?:(?:www|[a-z]{2})\.)?linkedin\.com/in/"
            if network == "linkedin" else r"(?:www\.)?github\.com/"
        )
        profile = re.compile(
            r"(?<![\w.@/-])(?:https?://)?" + path +
            r"([a-z0-9_-]+)/?(?=$|[\s?#,;|•·<>)\]]|\.(?:\s|$))",
            re.I,
        )
        link = profile.search(text)
        if link:
            # An earlier explicit contact may precede a reference's profile.
            text = text[:link.start()]
        label = re.compile(
            network + r"(?:[ \t]+profile)?(?P<sep>[ \t]*:[ \t]*|[ \t]+)(?P<at>@?)(?P<handle>[a-z0-9_-]+)\.?",
            re.I,
        )
        # Normalize PDF spacing without joining separate lines or table cells.
        text = re.sub(r"[^\S\n\r\t]", " ", text)
        # Keep a tabbed profile label together, without joining arbitrary cells.
        text = re.sub(r"\b(github|linkedin)[ \t]+profile\b", r"\1 profile", text, flags=re.I)
        # Explicit labels and @handles can disambiguate product names.
        products = {
            "profile", "actions", "learning", "enterprise", "copilot", "pages",
            "desktop", "cli", "codespaces", "projects", "packages", "skills",
        }

        def is_profile_pair(field: str) -> bool:
            pair = re.fullmatch(r"(?:github|linkedin)(?: profile)? +(@?[a-z0-9_-]+)\.?", field.strip(), re.I)
            return bool(pair and pair[1].casefold() not in products)

        # A colon and tab may introduce a handle (GitHub: followed by ada)
        # or a separate labelled contact cell in an extracted table.
        field_break = (
            r"\t(?=(?:github|linkedin) +@?[a-z0-9_-])|"
            r"[\n\r|•;,·]|(?<!:)\t|(?<=\s)[/–—-](?=\s)"
            r"|[ /\t](?=" + CONTACT_LABEL + r"[ \t]*:)"
        )

        # PDF extraction may wrap a value below its explicit label.
        def join_wrapped(match: re.Match) -> str:
            # A blank contact can sit directly above the next résumé section.
            # Use the same field boundary as the handle matcher, including
            # an adjacent contact such as "Actions. Phone: 5550123".
            field = re.split(field_break, match[2], maxsplit=1, flags=re.I)[0]
            first = field.partition(":")[0].strip().removesuffix(".").casefold()
            if (
                first in BODY_HEADINGS or first in STANDALONE_HEADINGS or first in products
                or first in CONTACT_HEADINGS or first in {"github", "tools", "technologies", "tech stack"}
            ):
                return match[0]
            return match[1] + " "

        text = re.sub(
            r"\b(" + network + r"(?: profile)? *:) *(?:\r\n?|\n)[ \t]*(?![ \t]|" + CONTACT_LABEL + r" *:)"
            r"(?=([^\r\n]*))",
            join_wrapped, text, flags=re.I,
        )
        # Isolate complete bracketed contacts while retaining path checks.
        text = re.sub(
            r"\(([^()\r\n]*)\)|\[([^\[\]\r\n]*)\]",
            lambda m: m[0] if m[1] and m[1].isdigit() else "|" + (m[1] if m[1] is not None else m[2]) + "|",
            text,
        )
        fallback = ""
        # Unlabelled table neighbors are weak evidence. Restrict them to
        # the contact header and prefer a direct URL over a bare cell.
        tab_handle = ""
        intro_handle = ""
        section = "header"
        introductions = {"profile", "summary", "professional summary", "objective"}
        for line in text.splitlines():
            if not line.strip():
                continue
            heading = re.split(r"[:\t|•;,·]", line, maxsplit=1)[0].strip().casefold()
            if heading in {"contact", "contact information", "contact details", "contact info", "personal details"}:
                section = "header"
            elif heading in introductions and section != "body":
                # A profile heading may introduce a contact table. Once prose
                # starts, do not treat later topic lists as account names.
                section = "intro"
            elif (
                heading in BODY_HEADINGS or heading in {"tools", "technologies", "tech stack"}
                or (heading in STANDALONE_HEADINGS and not line.partition(":")[2].strip())
            ):
                section = "body"
            elif section == "intro":
                # Only table columns may pair a bare label with a neighbor.
                # A comma-separated list of tools is not a contact table.
                cells = re.split(r"\t| \| ", line)
                # Only complete labelled pairs count within punctuation lists.
                labelled_pair = any(is_profile_pair(field) for field in re.split(field_break, line, flags=re.I))
                contact_row = labelled_pair or re.fullmatch(CONTACT_LABEL, line.strip(), re.I) or any(
                    re.fullmatch(CONTACT_LABEL + r" *:.*", cell.strip(), re.I)
                    or (i + 1 < len(cells) and re.fullmatch(CONTACT_LABEL, cell.strip(), re.I))
                    for i, cell in enumerate(cells)
                )
                phone = (
                    re.fullmatch(r"[+()\d .-]+", line.strip())
                    and 7 <= sum(c.isdigit() for c in line) <= 15
                    and not re.fullmatch(r"\d{4}\s*-\s*\d{4}", line.strip())
                )
                inline_heading = heading in STANDALONE_HEADINGS and line.partition(":")[2].strip()
                if not (contact_row or phone or inline_heading or re.fullmatch(r"[^\s@]+@[^\s@]+", line.strip())):
                    section = "body"

            for cell in re.split(field_break, line, flags=re.I):
                match = label.fullmatch(cell.strip())
                if not match:
                    continue
                handle = match["handle"]
                if ":" in match["sep"] or match["at"]:
                    return handle
                if handle.casefold() in products or re.fullmatch(CONTACT_LABEL, handle, re.I):
                    continue
                if section == "header":
                    fallback = fallback or handle
                elif section == "intro" and handle.casefold() not in COMMON_TOOLS:
                    intro_handle = intro_handle or handle
            if section == "body":
                continue
            # The Word extractor emits " | " for adjacent cells. Treat
            # a two-cell contact row like a tabbed pair, without bridging
            # empty cells or guessing across unrelated contact fields.
            cells = [cell.strip() for cell in line.split(" | ")]
            if len(cells) == 2 and re.fullmatch(network + r"(?: profile)? *:?", cells[0], re.I):
                first = cells[1].removesuffix(".").casefold()
                if (
                    re.fullmatch(r"@?[a-z0-9_-]+", first)
                    and first not in products and first not in COMMON_TOOLS
                    and first not in BODY_HEADINGS and first not in STANDALONE_HEADINGS
                    and not re.fullmatch(CONTACT_LABEL, first, re.I)
                ):
                    line = cells[0].rstrip(":").strip() + "\t" + cells[1]
            for row in re.split(r"[|•;,·]", line):
                cells = [cell.strip() for cell in row.split("\t") if cell.strip()]
                for key, value in zip(cells, cells[1:]):
                    match = label.fullmatch(f"{key} {value}")
                    if not match:
                        continue
                    handle = match["handle"]
                    if match["at"]:
                        return handle
                    if handle.casefold() not in products and not re.fullmatch(CONTACT_LABEL, handle, re.I):
                        if section == "intro":
                            if handle.casefold() not in COMMON_TOOLS:
                                intro_handle = intro_handle or handle
                        else:
                            tab_handle = tab_handle or handle
        return link.group(1) if link else tab_handle or fallback or intro_handle

    @staticmethod
    def _resume_basics(text: str) -> tuple[str, Dict[str, Any]]:
        """Clean the input and extract the same contact fields for both upload routes."""
        result = {
            "name": "",
            "jobTitle": "",
            "email": "",
            "phone": "",
            "linkedin": "",
            "github": "",
            "website": "",
            "location": "",
            "summary": "",
            "experience": [],
            "education": [],
            "skills": [],
            "projects": [],
            "certifications": []
        }
        
        # Clean up text
        text = re.sub(r'[♂¶]', '', text)
        text = re.sub(r'obile-alt', '', text)
        text = re.sub(r'envel⌢', '', text)
        text = re.sub(r'/linkedin-in(?=linkedin)', '', text)
        
        # HEURISTIC EXTRACTION (Safety Fallback)
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        result["name"] = AIService._header_name(lines)

        email_match = re.search(r'[\w\.\-\+]+@[\w\.\-]+\.\w+', text)
        if email_match: result["email"] = email_match.group()
        
        phone_match = re.search(r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', text)
        if phone_match: result["phone"] = phone_match.group().strip()
        
        result["linkedin"] = AIService._profile_handle(text, "linkedin")
        result["github"] = AIService._profile_handle(text, "github")

        portfolio_match = re.search(r'(portfolio|website):?\s*(https?://\S+|www\.\S+)', text, re.I)
        if portfolio_match: result["website"] = portfolio_match.group(2)
        
        # Extract location
        # Whole words only ("ca" in "Jessica" is not California) and an uppercase state code.
        location_match = re.search(
            r'(?<![A-Za-z])(Philadelphia|Pune|Boston|New York|San Francisco|Seattle|Los Angeles|Chicago|NJ|PA|CA|India|USA)(?![A-Za-z])'
            r'[,\s]*((?-i:[A-Z]{2}(?![A-Za-z])))?\s*(\d{5})?',
            text,
            re.I,
        )
        if location_match:
            loc_parts = [p for p in location_match.groups() if p]
            result["location"] = " ".join(loc_parts)
        
        return text, result

    async def parse_resume(self, text: str) -> Dict[str, Any]:
        """Parse resume text, using local sections if the provider fails."""
        text, result = self._resume_basics(text)
        # AI-POWERED EXTRACTION (Primary)
        if self.is_configured:
            try:
                # Use up to 25,000 characters for speed/context balance
                clipped_text = text[:25000]
                
                prompt = f"""EXTRACT RESUME DATA INTO JSON.
FAST & ACCURATE.

Output JSON only:
{{
  "name": "", "jobTitle": "", "email": "", "phone": "", "location": "",
  "linkedin": "", "github": "", "website": "", "summary": "",
  "skills": [],
  "experience": [{{"company": "", "role": "", "location": "", "duration": "", "description": ""}}],
  "education": [{{"institution": "", "degree": "", "field": "", "graduation_year": ""}}],
  "projects": [{{"name": "", "description": ""}}],
  "certifications": []
}}

RESUME TEXT:
{clipped_text}
"""
                
                response = await self.get_completion(prompt, "You are a high-speed JSON extraction engine. Return ONLY the JSON object.")
                
                # Robust extraction from markdown if AI ignores instructions
                clean_response = response.strip()
                if "```json" in clean_response:
                    clean_response = clean_response.split("```json")[1].split("```")[0].strip()
                elif "```" in clean_response:
                    clean_response = clean_response.split("```")[1].split("```")[0].strip()
                
                # FINAL FALLBACK: Find first { and last }
                try:
                    ai_result = json.loads(clean_response)
                except json.JSONDecodeError:
                    match = re.search(r'(\{.*\})', clean_response, re.DOTALL)
                    if match:
                        ai_result = json.loads(match.group(1))
                    else:
                        raise
                
                # The provider wrapper returns an error object on request failure.
                ai_result = self._resume_fields(ai_result, text)
                result.update(ai_result)
                return result
            except Exception as e:
                logger.warning(f"AI parsing failed, using heuristic results: {str(e)}")

        result.update(self._offline_resume_sections(text))
        return result
        
    async def stream_parse_resume(self, text: str):
        """Stream resume parsing results via SSE format."""
        
        # 1. Initial status
        yield "data: " + json.dumps({"status": "extracting", "message": "Reading file content..."}) + "\n\n"
        await asyncio.sleep(0.1)

        text, result = self._resume_basics(text)
        if not self.is_configured:
            result.update(self._offline_resume_sections(text))

        yield "data: " + json.dumps({"status": "heuristics", "data": result}) + "\n\n"

        # 3. AI Powered Streaming Extraction
        if self.is_configured:
            yield "data: " + json.dumps({"status": "analyzing", "message": "AI is analyzing your profile nodes..."}) + "\n\n"
            
            clipped_text = text[:25000]
            prompt = f"EXTRACT RESUME DATA INTO JSON. FAST & ACCURATE.\n\nJSON SCHEMA:\n{{\"name\": \"\", \"jobTitle\": \"\", \"email\": \"\", \"phone\": \"\", \"location\": \"\", \"linkedin\": \"\", \"github\": \"\", \"website\": \"\", \"summary\": \"\", \"skills\": [], \"experience\": [], \"education\": [], \"projects\": [], \"certifications\": []}}\n\nRESUME:\n{clipped_text}"
            
            content_accumulated = ""
            async for chunk in self.stream_completion(prompt, "Return ONLY valid JSON. Accuracy is paramount.", temperature=0.0):
                content_accumulated += chunk
                # Periodically send accumulated data
                yield "data: " + json.dumps({"status": "streaming", "chunk": chunk}) + "\n\n"
            
            # Post-processing
            try:
                # Try to extract JSON if AI added markdown
                clean_json = content_accumulated.strip()
                if "```json" in clean_json:
                    clean_json = clean_json.split("```json")[1].split("```")[0].strip()
                elif "```" in clean_json:
                    clean_json = clean_json.split("```")[1].split("```")[0].strip()
                
                final_ai_data = self._resume_fields(json.loads(clean_json), text)
            except ValueError:
                # A failed or interrupted stream may contain only an error object
                # or a partial response. Never save it as the completed profile.
                result.update(self._offline_resume_sections(text))
                yield "data: " + json.dumps({"status": "completed", "data": result, "message": "Used local parsing."}) + "\n\n"
            else:
                # The editor saves the completed event, not the earlier
                # heuristics preview. Keep local contacts when the provider
                # returned only part of the profile or unusable scalars.
                result.update(final_ai_data)
                yield "data: " + json.dumps({"status": "completed", "data": result}) + "\n\n"
        else:
            yield "data: " + json.dumps({"status": "completed", "data": result, "message": "AI not configured, used heuristic parsing."}) + "\n\n"
