## README.md for the Job Application Multi-Agent System

```markdown
# Job Application Multi-Agent System

This project implements a sophisticated multi-agent system designed to streamline the job application process using LangGraph, a framework for building stateful, multi-actor applications with LLMs.

## Project Overview

The system simulates an intelligent agent that analyzes a candidate's resume and an introductory document, then autonomously searches for relevant job postings, selects the most suitable one, and tailors the resume to maximize the chances of a match. It incorporates human-in-the-loop decision points for critical choices, ensuring user oversight.

## Key Features

*   **Profile Analyzer (Agent 1):** Extracts key skills, suggests job roles, and generates search keywords from the candidate's resume and intro document.
*   **Job Search Agent (Agent 2):** Utilizes a search tool (e.g., SerperDevTool) to find relevant job postings based on the generated keywords and roles.
*   **Job Selector:** Identifies and extracts a target job posting from the search results for detailed analysis.
*   **Match Analyzer (Agent 3):** Calculates a similarity score between the candidate's resume and the selected job description using embedding similarity (cosine similarity). It also performs an LLM-driven skill gap analysis.
*   **Resume Tailor (Agent 4):** Revises the candidate's resume based on the identified skill gaps and weak matches to improve the similarity score, without fabricating experience.
*   **Human-in-the-Loop:** Integrates user intervention at key decision points, such as applying for jobs below a certain similarity threshold or confirming an application.
*   **Iterative Refinement:** The system can iteratively tailor the resume for a selected job up to a maximum number of revisions, aiming to achieve a higher match score.

## Technologies Used

*   **LangGraph:** For orchestrating the multi-agent workflow and managing state.
*   **LangChain:** For structured LLM outputs and prompt engineering.
*   **Groq (Llama 3.1):** As the primary Large Language Model for agents.
*   **Sentence Transformers:** For generating embeddings to calculate resume-job description similarity.
*   **SerperDevTool:** For performing real-time job searches.
*   **Pydantic:** For defining structured data models (`AppState`, `ProfileAnalysis`, `SkillGapAnalysis`, `ResumeRevision`).

## How It Works

The system operates as a state machine where each node represents an agent or a decision point. The `AppState` maintains the context across the graph, including the resume, job postings, scores, and revision history. Conditional edges dictate the flow, enabling dynamic decision-making based on similarity scores and user input.

## Setup and Usage

1.  **Install Dependencies:**

    ```bash
    pip install langgraph pydantic sentence-transformers scikit-learn langchain-groq crewai_tools
    ```

2.  **API Keys:** Set up your `GROQ_API_KEY` and `SERPER_API_KEY` as environment variables or using Colab secrets.

3.  **Run the Notebook:** Execute the cells sequentially. The system will prompt for human intervention at specific points.

4.  **Input:** Provide your `resume.md` file (or similar text) and an `intro_doc` describing your background.

## Example Workflow

1.  **Initial Profile Analysis:** The system analyzes your resume and intro, suggesting roles and keywords.
2.  **Job Search:** Finds potential job postings.
3.  **Job Selection:** Picks a top job and calculates an initial similarity score.
4.  **Resume Tailoring Loop:** If the score is below threshold, it identifies skill gaps and revises the resume. This process can repeat.
5.  **Human Decision:** At certain points (e.g., if the score is low, or maximum revisions are reached), the user is asked whether to apply or skip.

This system provides a powerful demonstration of autonomous agents working in concert with human oversight to tackle complex, real-world tasks like job applications.
```