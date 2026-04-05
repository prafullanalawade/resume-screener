"""
Resume evaluation using Groq (Free API)
"""
import re
from typing import Dict
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain

class ResumeEvaluator:
    def __init__(self, api_key: str):
        """Initialize Groq model for evaluation"""
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=api_key,
            temperature=0.3
        )
    
    def evaluate_resume(self, resume_text: str, job_description: str) -> Dict:
        """Evaluate a single resume against job description"""
        resume_text = resume_text[:3000]
        job_description = job_description[:2000]
        
        prompt_template = PromptTemplate(
            input_variables=["resume", "job_description"],
            template="""
You are an expert HR recruiter. Evaluate the following resume against the job description.

JOB DESCRIPTION:
{job_description}

RESUME:
{resume_text}

Provide your response in this EXACT format:

SCORE: [number between 0-100]

STRENGTHS:
- [strength 1]
- [strength 2]
- [strength 3]

VERDICT: [Strong Fit / Moderate Fit / Weak Fit]

REASONING: [2-3 sentences explaining your score]
"""
        )
        
        try:
            chain = LLMChain(llm=self.llm, prompt=prompt_template)
            result = chain.run(resume_text=resume_text, job_description=job_description)
            return self._parse_evaluation(result)
        except Exception as e:
            return {
                "score": 0,
                "verdict": "Evaluation Failed",
                "strengths": [f"Error: {str(e)[:100]}"],
                "full_analysis": str(e)
            }
    
    def _parse_evaluation(self, text: str) -> Dict:
        """Extract structured data from LLM response"""
        score_match = re.search(r'SCORE:\s*(\d+)', text)
        score = int(score_match.group(1)) if score_match else 50
        
        verdict_match = re.search(r'VERDICT:\s*(\w+(?:\s+\w+)?)', text)
        verdict = verdict_match.group(1) if verdict_match else "Not Rated"
        
        strengths = []
        strengths_section = re.search(r'STRENGTHS:\n(.*?)(?=\n\w+:|$)', text, re.DOTALL)
        if strengths_section:
            strengths_raw = strengths_section.group(1).strip()
            strengths = [
                s.strip('- ').strip() 
                for s in strengths_raw.split('\n') 
                if s.strip() and s.strip().startswith('-')
            ]
        
        strengths = strengths[:3] if strengths else ["No specific strengths identified"]
        
        return {
            "score": min(100, max(0, score)),
            "verdict": verdict,
            "strengths": strengths,
            "full_analysis": text
        }