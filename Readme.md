# Deployed streamlit app:-
https://multi-agent-job-application-system-dkpc8yagfkkz9usjxyadzm.streamlit.app/

(!Note:- In order to view code, please check the .pdf file since github is unable to load the .ipynb file)
# Job Application Multi-Agent System

This project implements a multi-agent system using LangGraph to streamline the job application process.

## Project Overview

The system analyzes a candidate's resume and introductory document, searches for relevant job postings, selects the best match, and tailors the resume to improve fit. It also includes human-in-the-loop checkpoints for important decisions.

## Key Features

- Profile Analyzer: extracts key skills, suggests roles, and generates search keywords.
- Job Search Agent: uses a search tool to find relevant job postings.
- Job Selector: identifies the most relevant posting for deeper analysis.
- Match Analyzer: computes similarity between the resume and job description and performs a skill-gap analysis.
- Resume Tailor: revises the resume based on identified gaps without inventing experience.
- Human-in-the-Loop: allows user review at key decision points.
- Iterative Refinement: improves the resume over multiple rounds if needed.

## Technologies Used

- LangGraph
- LangChain
- Groq (Llama 3.1)
- Sentence Transformers
- SerperDevTool
- Pydantic

## How It Works

The app runs as a stateful workflow. Each node represents an agent or decision point, and shared state tracks the resume, job listings, scores, and revision history.

## Setup and Usage

1. Install dependencies:

   ```bash
   pip install langgraph pydantic sentence-transformers scikit-learn langchain-groq crewai_tools
   ```

2. Set the `GROQ_API_KEY` and `SERPER_API_KEY` environment variables.
3. Run the notebook cells in order.
4. Provide a resume file and an introductory document as input.

## Example Workflow

1. Analyze the profile and suggest roles and keywords.
2. Search for relevant postings.
3. Select the best job and calculate an initial match score.
4. Tailor the resume if the score is below the threshold.
5. Ask the user whether to apply or skip at key checkpoints.

This system demonstrates how autonomous agents can collaborate with human oversight to handle complex real-world tasks.
