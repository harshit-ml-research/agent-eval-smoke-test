import json
from eval_smoke.harness.agent import run_agent
from eval_smoke.models.backend import Generation

class Backend:
    def __init__(self, responses):
        self.responses=iter(responses)
        self.requests=[]
    def generate(self, **kwargs):
        self.requests.append(kwargs)
        item=next(self.responses)
        return item if isinstance(item,Generation) else Generation(item,0)

def call(arguments='{"a":1,"b":2}'):
    return {'role':'assistant','tool_calls':[{'id':'x','function':{'name':'add','arguments':arguments}}]}

def run(backend, **kwargs):
    return run_agent(backend,'test','investigate','system',True,finalize_on_last_turn=True,research_controller=True,**kwargs)

def test_canonical_repeat_is_blocked_across_turns():
    executed=[]
    b=Backend([call(),call('{"b":2,"a":1}'),{'role':'assistant','content':'done'}])
    r=run(b,max_turns=5,execute_tool=lambda *args:executed.append(args) or {'ok':True,'result':3})
    assert r['status']=='completed'
    assert len(executed)==1 and r['tool_calls']==1
    assert r['trajectory'][1]['controller_events'][0]['kind']=='blocked_repeat'
    assert 'Repeated unchanged' in b.requests[2]['messages'][-1]['content']

def test_final_call_never_executes_and_gets_one_repair():
    b=Backend([call(),{'role':'assistant','content':'done'}])
    r=run(b,max_turns=2,execute_tool=lambda *args:(_ for _ in ()).throw(AssertionError('executed')))
    assert r['status']=='completed' and r['tool_calls']==0
    assert all(req['tools']==[] for req in b.requests)

def test_final_repair_is_bounded():
    b=Backend([call(),call()])
    r=run(b,max_turns=2)
    assert r['status']=='unexpected_tool_call' and len(b.requests)==2

def test_invalid_diagnosis_corrected_without_tool_execution():
    b=Backend([{'role':'assistant','content':'bad'},{'role':'assistant','content':'{}'}])
    r=run(b,max_turns=2,validate_answer=json.loads)
    assert r['status']=='completed' and r['error'] is None
    assert 'Diagnosis rejected' in b.requests[1]['messages'][-2]['content']

def test_parser_failure_is_preserved_and_never_salvaged():
    failed=Generation(call(),0,raw_response={'parser_error':'Unclosed tool_call block','raw_text':'<tool_call>'})
    b=Backend([failed,{'role':'assistant','content':'{}'}])
    r=run(b,max_turns=3,execute_tool=lambda *args:(_ for _ in ()).throw(AssertionError('executed')))
    assert r['status']=='completed' and r['tool_calls']==0
    assert r['trajectory'][0]['response']['raw_text']=='<tool_call>'
    assert all(m.get('tool_calls') is None for m in b.requests[1]['messages'])
    assert b.requests[1]['tools']==[]

def test_total_generation_budget_and_reserved_final_turns():
    b=Backend([call(json.dumps({'a':i,'b':1})) for i in range(9)])
    r=run(b,max_turns=9)
    assert len(b.requests)==9 and r['tool_calls']==7
    assert b.requests[6]['tools'] and b.requests[7]['tools']==[] and b.requests[8]['tools']==[]
