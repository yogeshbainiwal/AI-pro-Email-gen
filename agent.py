import os
from typing import TypedDict
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0.7)

class EmailOutput(BaseModel):
    subject: str = Field(description='High-converting, concise email subject line')
    body: str = Field(description='Persuasive B2B email body under 120 words')

structured_llm = llm.with_structured_output(EmailOutput)

class AgentState(TypedDict):
    company_name: str
    value_prop: str
    language: str
    subject: str
    draft: str
    critique: str
    revision_count: int

def draft_email(state: AgentState):
    prompt = f'You are an elite B2B sales strategist. Write a high-converting cold email to {state["company_name"]}. Offering: {state["value_prop"]}. Language: {state["language"]} (If Japanese, use natural, respectful business Keigo). Previous Critique: {state.get("critique", "None")}.'
    res = structured_llm.invoke(prompt)
    return {'subject': res.subject, 'draft': res.body, 'revision_count': state.get('revision_count', 0) + 1}

def critique_email(state: AgentState):
    prompt = f'Review this cold email for {state["company_name"]}:\nSubject: {state["subject"]}\nBody: {state["draft"]}\nCheck tone, cultural fit for {state["language"]}, and conciseness. If ready to send, reply ONLY: APPROVED. Otherwise give 2 bullet points to improve.'
    res = llm.invoke(prompt)
    return {'critique': res.content}

def should_continue(state: AgentState):
    if 'APPROVED' in state['critique'].upper() or state['revision_count'] >= 3:
        return END
    return 'drafter'

workflow = StateGraph(AgentState)
workflow.add_node('drafter', draft_email)
workflow.add_node('critic', critique_email)
workflow.set_entry_point('drafter')
workflow.add_edge('drafter', 'critic')
workflow.add_conditional_edges('critic', should_continue, {END: END, 'drafter': 'drafter'})
agent_executor = workflow.compile()
