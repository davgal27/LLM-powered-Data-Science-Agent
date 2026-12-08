import json 
import os
import ollama
import httpx
from agent.communication import setup_response
from agent.tool_manager import get_all_tools, dispatch_tool, get_tool_type, TOOLS, run_the_numbers
from agent.output_manager import log, gen_decision_log, gen_llm_trace

# agent loop adapted from step 7 of the provided notebook
''' pseudocode kept for ease of reference while implementing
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

MAX_STEPS = 12 
def tool_call_is_text(answer):
    # checking if the tool calls list was updated was an initial idea,
    # however that is also the case for the final answer; so that isnt a valid check
    # both ideas of the subsequent checks come from the notebook regex line. 
    # check 1: is tool_call written explicitly
    if "<tool_call>" in answer: 
        return True
    # check 2: is there a "name:" followed by name of the function written?
    for tool_type in TOOLS:
        for name in TOOLS[tool_type]:
            if f'"name": "{name}"' in answer:
                return True

    return False # checks pass; it looks like a tool call because it is one 

def run_agent(task, system, config, client, options, output_dir, context , history = None):
    # history = [user_request]
    if history:
        history = list(history)
    else:
        history = [{"role": "system", "content": system}]
    history.append({"role": "user", "content": task})

    print("\n========== TASK ==========")
    print(task)

    allowed = config["allowed"]
    tools = get_all_tools(allowed)

    what_python_gave = {} # for number verification
    #for step in range(MAX_STEPS):
    for step in range(1, MAX_STEPS +1):

        #reply = model(history, tools) -> make one LLM request
        try: 
            reply = setup_response(config, client, history, options, tools)

        except (ConnectionError, ollama.ResponseError) as err:
            gen_llm_trace(output_dir, "model_error", step,model_id=config["model"], messages=history, error=str(err))
            raise 

        except httpx.TimeoutException as err: # request timeout
            gen_llm_trace(output_dir, "request_timeout", step,model_id=config["model"], messages=history, error=str(err))
            raise # dont convert this into a timeout error to distinguish between the req and wallclock timeouts

        # successfull model response    
        gen_llm_trace(output_dir, "model_call", step, model_id=reply.model, messages=history, response=reply.message)

        # history.append(reply) 
        history.append(reply.message)

        # if reply.is_final_answer: 
        # Assume that if there is an answer with no tool calls its the final message (idea from chatGPT)
        if reply.message.content and not reply.message.tool_calls:
            final_answer = reply.message.content
            
            # Below idea directly from notebook: 
            # Remove unwanted reasoning-like text that some models include
            # the model qwen3:4b-instruct-2507-q4_K_M does not have a thinking mode, so this is simply a preventive measure! 
            if "</think>" in final_answer:
                final_answer = final_answer.rsplit("</think>", 1)[-1].strip()
            # small models have tendency to write the tool calls instead of calling them 
            if tool_call_is_text(final_answer) == True:
                final_answer+=("WARNING: the model wrote the tool call instead of executing it")


            # numerical assertion checking during the final answer
            has_numerical_results = False # check if we need to perform numerical assertion in the first place
            for value in what_python_gave.values():
                if type(value) in (int, float):
                    has_numerical_results = True
                    break
            what_the_llm_gave = None
            if "NUMERICAL_RESULTS:" in final_answer:
                try:
                    #json load the split so that its saved as a dict instead of a string
                    what_the_llm_gave = json.loads(final_answer.split("NUMERICAL_RESULTS:", 1)[-1].strip())

                    # check if llm gave a dictionary, and if so, not an empty one (idea for these checks from chatGPt)
                    if not isinstance(what_the_llm_gave, dict): 
                        final_answer += (f"WARNING: numerical results invalid (not a dictionary!)")

                    elif what_the_llm_gave == {}: 
                        if has_numerical_results:
                            final_answer += (f"\nWARNING: the numerical results dictionary is empty!") 
                        else:
                            final_answer += (f"\nNo numerical results to verify")
                    else: 
                        is_verified, unsupported_assertions = run_the_numbers(what_python_gave, what_the_llm_gave)
                        if is_verified == False:
                            final_answer += (f"\nWARNING: Unsupported numerical assertions: {unsupported_assertions}")
                        else:
                            final_answer += "\nSUCCESS: All reported numerical results of the LLM match the python outputs."

                except json.JSONDecodeError as err:
                    final_answer += "\nWARNING: model provided incorrect formatting for numerical results"
            
            else:
                if has_numerical_results: 
                    final_answer += "\nWARNING: the model did not provide numerical results"
                else:
                    final_answer += "\nNo Numerical results to verify"

            # return reply.text
            return final_answer, history

        # if not reply.requests_tool:
        if not reply.message.tool_calls:
            # return "Stopped for another reason"
            return "Stopped for another reason", history

        # for request in reply.tool_requests: -> execute every requested function
        for request in reply.message.tool_calls:
            name = request.function.name
            args = dict(request.function.arguments)
            print(f"\n========== STEP {step}/{MAX_STEPS} ==========")
            print(f"MODEL REQUEST: {name}")
            print(f"ARGUMENTS: {json.dumps(args)}")

            tool_type = get_tool_type(name)
            # result = run_allowed_tool(request)
            result, is_error = dispatch_tool(tool_type, name, args, allowed, context)

            # chatGPT suggestion to make this a dict for better readability over my original
            # "proposed_action": (tool_type, name, args) in decision dict
            proposed_action = {
                "tool_type": tool_type,
                "name": name,
                "args": args
            }
            gen_llm_trace(output_dir, "tool_call", step, model_id = reply.model, proposed_action = proposed_action,
                tool_error = result if is_error else None)

            if is_error:
                print("[ERROR]: ", json.dumps(result, ensure_ascii=False))
                executed_action = None
                check_of_decision = "The action was unsuccessful. Nothing to verify."
            elif is_error == False:
                what_python_gave.update(result) # update for when we verify numbers in the final answer
                print("PYTHON OUTPUT:")
                print(json.dumps(result, indent=4, ensure_ascii=False))

                executed_action = proposed_action

                if "check_of_decision" in result: # each function returns a check in its result
                    check_of_decision = result["check_of_decision"]
                else:
                    check_of_decision = None

            # LLM will be asked to give REASONING: <justification>, so we isolate that from the message content
            reasoning = None
            if reply.message.content:
                if "REASONING:" in reply.message.content:
                    reasoning = reply.message.content.split("REASONING:", 1)[1].strip()

            gen_decision_log(output_dir, step, history, proposed_action, executed_action, result, reasoning,
                is_error, check_of_decision)

            #history.append(result)
            history.append({
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(result, ensure_ascii = False)
            })
    #return "Step budget exhausted"
    return "Stopped: reached the maximum number of rounds.", history