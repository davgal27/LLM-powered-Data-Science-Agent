import json 
from agent.communication import setup_response
from agent.tool_manager import get_all_tools, dispatch_tool

# agent loop adapted from step 7 of the provided notebook
'''
history = [user_request]
for step in range(MAX_STEPS):
    reply = model(history, tools)
    history.append(reply)
    if reply.is_final_answer:
        return reply.text
    if not reply.requests_tool:
        return "Stopped for another reason"
    for request in reply.tool_requests:
        result = run_allowed_tool(request)
        history.append(result)
return "Step budget exhausted"
'''
