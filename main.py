from uuid import uuid4
from threading import Lock
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from research_assistant import graph

app = FastAPI(title='Research Studio')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173','http://127.0.0.1:5173'], allow_methods=['*'], allow_headers=['*'])
jobs = {}
lock = Lock()
class Start(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    max_analysts: int = Field(default=3, ge=1, le=5)
class Feedback(BaseModel):
    feedback: str = Field(min_length=1, max_length=2000)

def run_job(id, initial=None, feedback=None):
    config = {'configurable': {'thread_id': id}, 'recursion_limit': 100}
    try:
        if feedback is not None:
            graph.update_state(config, {'human_analyst_feedback': feedback}, as_node='create_analysts')
        graph.invoke(initial, config=config)
        state = graph.get_state(config)
        values = state.values
        analysts = [a.model_dump() if hasattr(a,'model_dump') else a for a in values.get('analysts', [])]
        report = values.get('final_report')
        status = 'complete' if report else 'review' if 'human_feedback' in state.next else 'error'
        result = {'status': status, 'analysts': analysts, 'report': report, 'error': 'Unexpected graph state' if status == 'error' else None}
    except Exception as exc:
        result = {'status':'error','error':str(exc)}
    with lock:
        jobs[id].update(result)

@app.post('/api/research', status_code=202)
def start(body: Start, tasks: BackgroundTasks):
    id = str(uuid4())
    with lock:
        jobs[id] = {'id':id,'status':'planning','analysts':[],'report':None,'error':None}
    tasks.add_task(run_job,id,{'topic':body.topic,'max_analysts':body.max_analysts,'human_analyst_feedback':''})
    return {'id':id}

@app.get('/api/research/{id}')
def status(id: str):
    with lock:
        if id not in jobs: raise HTTPException(404,'Research not found')
        return dict(jobs[id])

@app.post('/api/research/{id}/feedback', status_code=202)
def feedback(id: str, body: Feedback, tasks: BackgroundTasks):
    with lock:
        if id not in jobs: raise HTTPException(404,'Research not found')
        if jobs[id]['status'] != 'review': raise HTTPException(409,'Not awaiting review')
        jobs[id]['status'] = 'researching' if body.feedback.lower() == 'approve' else 'planning'
    tasks.add_task(run_job,id,feedback=body.feedback)
    return {'id':id}
