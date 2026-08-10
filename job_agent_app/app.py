"""
AI-Powered Job Application Agent System — Streamlit UI
Wraps the LangGraph multi-agent pipeline (profile analysis -> job search ->
match scoring -> resume tailoring -> human-in-the-loop decisions) in a
Streamlit app that can be deployed for free on Streamlit Community Cloud.
"""

import json
import os
from typing import List, Literal, Optional, TypedDict

import requests
import streamlit as st
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from crewai_tools import SerperDevTool
except Exception:
    SerperDevTool = None

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Job Application Agent", page_icon="🧑‍💻", layout="wide")

SIMILARITY_THRESHOLD = 0.25
MAX_REVISIONS = 3
IMPROVEMENT_EPSILON = 0.02


def get_secret(name):
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return None


# --------------------------------------------------------------------------
# Structured output schemas
# --------------------------------------------------------------------------
class ProfileAnalysis(BaseModel):
    key_skills: List[str] = Field(description="Core skills from resume + intro doc")
    suggested_roles: List[str] = Field(description="Job titles worth searching for")
    search_keywords: List[str] = Field(description="Keywords for the job search agent")


class SkillGapAnalysis(BaseModel):
    missing_skills: List[str]
    weak_matches: List[str]
    rationale: str = Field(description="1-2 sentence explanation of the score")


class ResumeRevision(BaseModel):
    updated_resume: str
    changes_made: List[str]
    can_improve_further: bool = Field(
        description="False only if no further honest, non-fabricated changes are possible"
    )


class AppState(TypedDict):
    resume_text: str
    intro_doc: str

    key_skills: List[str]
    suggested_roles: List[str]
    search_keywords: List[str]

    candidate_jobs: List[dict]
    selected_job: Optional[dict]

    current_resume: str
    similarity_score: float
    score_history: List[float]
    skills_gap: Optional[SkillGapAnalysis]
    iteration_count: int
    can_improve_further: bool

    user_decision: Optional[Literal["apply", "skip"]]
    status: str


# --------------------------------------------------------------------------
# Cached resources (models + compiled graph) — created once per server process
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading language model & embedder...")
def load_models(groq_api_key: str):
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=groq_api_key)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return llm, embedder


def search_job_postings(keywords: List[str], roles: List[str], serper_key: str) -> List[dict]:
    result = []

    if SerperDevTool is not None:
        os.environ["SERPER_API_KEY"] = serper_key
        search_tool = SerperDevTool(n_results=5)
        for role in roles:
            for keyword in keywords:
                query = f"Find latest job opening for {role} and {keyword}"
                try:
                    response = search_tool.run(search_query=query)
                    if isinstance(response, str):
                        try:
                            data = json.loads(response)
                        except json.JSONDecodeError:
                            data = {"raw_text_result": response}
                    else:
                        data = response
                    result.append(
                        {
                            "role_searched": role,
                            "keyword_searched": keyword,
                            "query": query,
                            "search_data": data,
                        }
                    )
                except Exception as e:
                    st.warning(f"Search error for {role} + {keyword}: {e}")
                    continue
        return result

    if not serper_key:
        return result

    endpoint = "https://google.serper.dev/search"
    headers = {"X-API-KEY": serper_key, "Content-Type": "application/json"}
    for role in roles:
        for keyword in keywords:
            query = f"Find latest job opening for {role} and {keyword}"
            try:
                response = requests.post(
                    endpoint, headers=headers, json={"q": query, "num": 5}, timeout=30
                )
                response.raise_for_status()
                data = response.json()
                result.append(
                    {
                        "role_searched": role,
                        "keyword_searched": keyword,
                        "query": query,
                        "search_data": data,
                    }
                )
            except Exception as e:
                st.warning(f"Search error for {role} + {keyword}: {e}")
                continue
    return result


@st.cache_resource(show_spinner=False)
def build_graph(_llm, _embedder, serper_key: str):
    """Build and compile the LangGraph pipeline. Cached so the MemorySaver
    checkpointer persists across Streamlit reruns within the same session."""

    llm = _llm
    embedder = _embedder

    def profile_analyzer_node(state: AppState) -> dict:
        structured_llm_output = llm.with_structured_output(ProfileAnalysis)
        result = structured_llm_output.invoke(
            f"Resume:\n{state['resume_text']}\n\nIntro doc:\n{state['intro_doc']}\n\n"
            "Extract key skills and suggest 3-5 job roles plus search keywords."
        )
        return {
            "key_skills": result.key_skills,
            "suggested_roles": result.suggested_roles,
            "search_keywords": result.search_keywords,
            "status": "profile analyzed: skills, roles, and keywords extracted.",
        }

    def job_search_node(state: AppState) -> dict:
        jobs = search_job_postings(state["search_keywords"], state["suggested_roles"], serper_key)
        return {"candidate_jobs": jobs, "status": f"found {len(jobs)} candidate jobs"}

    def select_job_node(state: AppState) -> dict:
        selected_job_data = None
        for search_entry in state["candidate_jobs"]:
            search_data = search_entry.get("search_data")
            if search_data:
                listings = None
                if isinstance(search_data, dict) and "organic_results" in search_data:
                    listings = search_data["organic_results"]
                elif isinstance(search_data, list) and search_data:
                    listings = search_data
                if listings:
                    job_listing = listings[0]
                    selected_job_data = {
                        "title": job_listing.get("title", "No Title"),
                        "url": job_listing.get("link", "No URL"),
                        "description": job_listing.get("snippet", "No Description"),
                    }
                    break

        if selected_job_data is None:
            selected_job_data = {
                "title": "No Job Found",
                "url": "N/A",
                "description": "No job description available.",
            }

        return {
            "selected_job": selected_job_data,
            "current_resume": state["resume_text"],
            "iteration_count": 0,
            "score_history": [],
            "status": f"selected job: {selected_job_data['title']}",
        }

    def match_analyzer_node(state: AppState) -> dict:
        resume_vec = embedder.encode([state["current_resume"]])
        job_vec = embedder.encode([state["selected_job"]["description"]])
        score = float(cosine_similarity(resume_vec, job_vec)[0][0])

        structured_llm = llm.with_structured_output(SkillGapAnalysis)
        gaps = structured_llm.invoke(
            f"Resume:\n{state['current_resume']}\n\n"
            f"Job description:\n{state['selected_job']['description']}\n\n"
            "List missing skills, weak matches, and a short rationale for the fit."
        )
        return {
            "similarity_score": score,
            "score_history": state["score_history"] + [score],
            "skills_gap": gaps,
            "status": f"scored {score:.2f}",
        }

    def resume_tailor_node(state: AppState) -> dict:
        structured_llm = llm.with_structured_output(ResumeRevision)
        revision = structured_llm.invoke(
            f"Current resume:\n{state['current_resume']}\n\n"
            f"Intro doc (background only — don't invent anything not grounded here):\n"
            f"{state['intro_doc']}\n\n"
            f"Job Description:\n{state['selected_job']['description']}\n\n"
            f"Missing skills:{state['skills_gap'].missing_skills}\n"
            f"Weak Matches: {state['skills_gap'].weak_matches}\n\n"
            "Revise the resume to better reflect real, existing experience relevant "
            "to this job. Do not fabricate skills or experience."
        )
        return {
            "current_resume": revision.updated_resume,
            "iteration_count": state["iteration_count"] + 1,
            "can_improve_further": revision.can_improve_further,
            "status": "resume revised",
        }

    def ask_user_below_threshold_node(state: AppState) -> dict:
        decision = interrupt(
            {
                "reason": "below_threshold",
                "score": state["similarity_score"],
                "job_title": state["selected_job"]["title"],
                "question": "This job scored below the similarity threshold before any "
                "tailoring. Apply anyway?",
            }
        )
        return {"user_decision": decision, "status": f"user decided: {decision}"}

    def ask_user_exhausted_node(state: AppState) -> dict:
        decision = interrupt(
            {
                "reason": "revisions_exhausted",
                "score": state["similarity_score"],
                "score_history": state["score_history"],
                "question": "The resume still falls below threshold and can't be "
                "improved further without fabricating experience. Apply anyway?",
            }
        )
        return {"user_decision": decision, "status": f"user decided: {decision}"}

    def confirm_apply_node(state: AppState) -> dict:
        decision = interrupt(
            {
                "reason": "ready_to_apply",
                "score": state["similarity_score"],
                "question": "Resume meets the threshold. Apply with this version?",
            }
        )
        return {"user_decision": decision, "status": f"user decided: {decision}"}

    def route_after_score(state: AppState) -> str:
        if state["iteration_count"] == 0:
            return "tailor" if state["similarity_score"] >= SIMILARITY_THRESHOLD else "ask_below_threshold"
        if state["similarity_score"] >= SIMILARITY_THRESHOLD:
            return "confirm_apply"
        exhausted = (
            state["iteration_count"] >= MAX_REVISIONS
            or not state.get("can_improve_further", True)
        )
        return "ask_exhausted" if exhausted else "tailor"

    graph = StateGraph(AppState)
    graph.add_node("profile", profile_analyzer_node)
    graph.add_node("search", job_search_node)
    graph.add_node("select", select_job_node)
    graph.add_node("score", match_analyzer_node)
    graph.add_node("tailor", resume_tailor_node)
    graph.add_node("ask_below_threshold", ask_user_below_threshold_node)
    graph.add_node("ask_exhausted", ask_user_exhausted_node)
    graph.add_node("confirm_apply", confirm_apply_node)

    graph.add_edge(START, "profile")
    graph.add_edge("profile", "search")
    graph.add_edge("search", "select")
    graph.add_edge("select", "score")
    graph.add_conditional_edges(
        "score",
        route_after_score,
        {
            "tailor": "tailor",
            "ask_below_threshold": "ask_below_threshold",
            "ask_exhausted": "ask_exhausted",
            "confirm_apply": "confirm_apply",
        },
    )
    graph.add_edge("tailor", "score")
    graph.add_edge("ask_exhausted", END)
    graph.add_edge("ask_below_threshold", END)
    graph.add_edge("confirm_apply", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------
# Sidebar — API keys & inputs
# --------------------------------------------------------------------------
st.sidebar.title("⚙️ Setup")

groq_key_default = get_secret("GROQ_API_KEY") or ""
serper_key_default = get_secret("SERPER_API_KEY") or ""

groq_api_key = st.sidebar.text_input(
    "Groq API key", value=groq_key_default, type="password",
    help="Get a free key at console.groq.com",
)
serper_api_key = st.sidebar.text_input(
    "Serper API key", value=serper_key_default, type="password",
    help="Get a free key at serper.dev (used for live job search)",
)

st.sidebar.divider()
st.sidebar.caption(
    "This app runs a 4-agent LangGraph pipeline: profile analysis → job search → "
    "match scoring → resume tailoring, with human-in-the-loop checkpoints."
)

# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🧑‍💻 AI Job Application Agent")
st.write(
    "Paste your resume and a short intro/summary. The system will find a matching "
    "job posting, score the fit, and iteratively tailor your resume — asking for "
    "your decision at key checkpoints."
)

col1, col2 = st.columns(2)
with col1:
    uploaded_resume = st.file_uploader("Upload resume (.md / .txt)", type=["md", "txt"])
    resume_text = st.text_area(
        "Or paste resume text",
        value=uploaded_resume.read().decode("utf-8") if uploaded_resume else "",
        height=300,
        placeholder="# Your Name\n\n## Skills\n...",
    )
with col2:
    intro_doc = st.text_area(
        "Intro / summary doc",
        height=300,
        placeholder="Highly driven Master's student in Computer Science specializing in...",
    )

run_clicked = st.button("🚀 Run pipeline", type="primary", use_container_width=True)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "candidate-1"
if "result" not in st.session_state:
    st.session_state.result = None
if "started" not in st.session_state:
    st.session_state.started = False

if run_clicked:
    if not groq_api_key:
        st.error("Please enter a Groq API key in the sidebar.")
        st.stop()
    if not resume_text.strip() or not intro_doc.strip():
        st.error("Please provide both a resume and an intro doc.")
        st.stop()

    llm, embedder = load_models(groq_api_key)
    app = build_graph(llm, embedder, serper_api_key)
    st.session_state.app = app
    st.session_state.thread_id = f"candidate-{hash((resume_text, intro_doc)) % 100000}"

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    initial_state = {"resume_text": resume_text, "intro_doc": intro_doc}

    with st.spinner("Running agents: profile → search → score → tailor..."):
        result = app.invoke(initial_state, config=config)

    st.session_state.result = result
    st.session_state.started = True

# --------------------------------------------------------------------------
# Render results / handle interrupts
# --------------------------------------------------------------------------
if st.session_state.started and st.session_state.result is not None:
    result = st.session_state.result
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    st.divider()
    st.subheader("Pipeline progress")

    if result.get("selected_job"):
        job = result["selected_job"]
        st.markdown(f"**Selected job:** {job['title']}  \n{job.get('url', '')}")
        st.caption(job.get("description", ""))

    if result.get("score_history"):
        st.line_chart({"similarity score": result["score_history"]})

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        st.warning(payload["question"])
        st.json({k: v for k, v in payload.items() if k != "question"})

        c1, c2 = st.columns(2)
        if c1.button("✅ Apply", use_container_width=True):
            with st.spinner("Recording decision..."):
                st.session_state.result = st.session_state.app.invoke(
                    Command(resume="apply"), config=config
                )
            st.rerun()
        if c2.button("⏭️ Skip", use_container_width=True):
            with st.spinner("Recording decision..."):
                st.session_state.result = st.session_state.app.invoke(
                    Command(resume="skip"), config=config
                )
            st.rerun()
    else:
        st.success(result.get("status", "Done."))
        final_resume = result.get("current_resume", "")
        if final_resume:
            st.subheader("Final tailored resume")
            st.markdown(final_resume)
            st.download_button(
                "⬇️ Download resume (.md)",
                data=final_resume,
                file_name="tailored_resume.md",
                mime="text/markdown",
                use_container_width=True,
            )

        if result.get("skills_gap"):
            with st.expander("Skill gap analysis"):
                gaps = result["skills_gap"]
                st.write("**Missing skills:**", ", ".join(gaps.missing_skills) or "None")
                st.write("**Weak matches:**", ", ".join(gaps.weak_matches) or "None")
                st.write("**Rationale:**", gaps.rationale)
