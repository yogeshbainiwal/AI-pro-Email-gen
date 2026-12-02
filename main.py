from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent import agent_executor

app = FastAPI(title='AI Email Gen - Autonomous SDR')

class OutreachRequest(BaseModel):
    company_name: str
    value_prop: str
    language: str = 'English'

@app.get('/')
def health_check():
    return {'status': 'Online', 'service': 'AI Email Gen'}

@app.post('/generate-outreach')
async def run_agent(request: OutreachRequest):
    try:
        state = {'company_name': request.company_name, 'value_prop': request.value_prop, 'language': request.language, 'revision_count': 0}
        result = agent_executor.invoke(state)
        return {'subject': result['subject'], 'final_email': result['draft'], 'revisions_taken': result['revision_count'], 'last_critique': result['critique']}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
