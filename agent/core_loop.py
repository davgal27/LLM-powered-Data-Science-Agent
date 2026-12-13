import json 
import os
import ollama
import httpx
from agent.verification import check_cleaning_decision, numerical_verification, check_specialisation_decision
from tools.specialisation_functions import specialisation_complete
from agent.communication import setup_response, CLEANING_PHASE_OVER, SPECIALISATION_PHASE_OVER
from agent.tool_manager import get_all_tools, dispatch_tool, get_tool_type, TOOLS
from agent.output_manager import log, gen_decision_log, gen_llm_trace
from tools.cleaning_functions import audit, problems_remain, compact_audit, compact_schema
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

MAX_STEPS = 12 # 8 cleaningm 3 specialization, 1 summary
MAX_TOOLS_PER_STEP = 1 # currently experimenting with 1 to see if we will reach the req limit
MAX_CLEANING_STEPS = 8
MAX_SPECIALISATION_STEPS = 3 
# having multiple tools per step may introduce some issues with stale decisions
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

    clean_slate_audit = audit(context)
    context["data_audit"]["clean_slate_audit"] = clean_slate_audit
    context["data_audit"]["current_audit"] = clean_slate_audit

    history.append({ 
        "role": "user",
        "content": json.dumps({
            "schema": compact_schema(context["schema"])
        })
    })
    current_phase = "cleaning"

    retained_problems = set()
    previous_error = None

    what_python_gave = {}
    for audit_result in clean_slate_audit.values():
        what_python_gave.update(audit_result["numerical_results"]) # for number verification
    #for step in range(MAX_STEPS):
    for step in range(1, MAX_STEPS +1):

        # do we need to change fase ?
        if current_phase == "cleaning":
            do_any_remain, limitations = problems_remain(context["data_audit"]["current_audit"])

            # cleaning is done if it is assumed to be done cleaning or if max cleaning steps reached
            if do_any_remain == False or step > MAX_CLEANING_STEPS:
                current_phase = "specialisation"
                context["data_audit"]["limitations"] = limitations

                history.append({
                    "role": "user",
                    "content": f"{CLEANING_PHASE_OVER}{json.dumps(limitations)}"
                })

        if current_phase == "specialisation":
            if step == MAX_STEPS or specialisation_complete(context):
                current_phase = "summary"
                history.append({
                    "role": "user",
                    "content": f"{SPECIALISATION_PHASE_OVER}{json.dumps(limitations)}"
                })
        # expose only necessary tools 
        if current_phase == "cleaning":
            allowed = ["cleaning"]

        elif current_phase == "specialisation":
            allowed = ["specialisation"]
        elif current_phase == "summary":
            allowed = []
        tools = get_all_tools(allowed)

        if current_phase == "cleaning":
            to_give_llm = [
                {"role": "system", "content": system},
                {"role": "user", "content": task},
                {
                    "role": "user",
                    "content": json.dumps({
                        "schema": compact_schema(context["schema"]),
                        "current_row_count": len(context["data"]),
                        "current_audit": compact_audit(
                            context["data_audit"]["current_audit"]
                        ),
                        "previous_actions": [
                            {
                                "tool": entry["action"]["name"],
                                "modifications": entry["modifications"]
                            }
                            for entry in context["data_audit"]["cleaning_history"][-1:]
                        ]
                    }, separators=(",", ":"))
                }
            ]
        elif current_phase == "specialisation":
            completed_plots = []

            for entry in context["specialisation"]["specialisation_history"]:
                completed_plots.append(entry["action"]["name"])

            tools = [tool for tool in tools
                if tool["function"]["name"] not in completed_plots] # prevent the same plot from being plotted 
        else:
            to_give_llm = list(history)

        #reply = model(history, tools) -> make one LLM request
        try: 
            reply = setup_response(config, client, to_give_llm, options, tools)

        except (ConnectionError, ollama.ResponseError) as err:
            gen_llm_trace(output_dir, "model_error", step,model_id=config["model"], messages=to_give_llm, error=str(err))
            raise 

        except httpx.TimeoutException as err: # request timeout
            gen_llm_trace(output_dir, "request_timeout", step,model_id=config["model"], messages=to_give_llm, error=str(err))
            raise # dont convert this into a timeout error to distinguish between the req and wallclock timeouts

        # successfull model response    
        gen_llm_trace(output_dir, "model_call", step, model_id=reply.model, messages=to_give_llm, response=reply.message)

        # history.append(reply) 
        history.append(reply.message)

        # if reply.is_final_answer: 
        if current_phase == "summary": 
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
            final_answer = numerical_verification(final_answer, what_python_gave)
            # return reply.text
            return final_answer, history

        # if not reply.requests_tool:
        if not reply.message.tool_calls:
            # return "Stopped for another reason" (in this case, no tool was called)
            print("WARNING: Model did not call a tool.")
            gen_llm_trace(output_dir, "missing_tool_call", step,model_id=reply.model,error="Model returned no tool call.")

            history.append({
                "role": "user",
                "content": ("A tool call is required in this phase. "
                    "Choose ONE available tool based on the audit.")
            })

            continue

        # for request in reply.tool_requests:
        for index, request in enumerate(reply.message.tool_calls):
            name = request.function.name
            args = dict(request.function.arguments)
            print(f"\n========== STEP {step}/{MAX_STEPS} ==========")
            print(f"MODEL REQUEST: {name}")
            print(f"ARGUMENTS: {json.dumps(args)}")

            tool_type = get_tool_type(name)

            # before running the tool, get the current audit
            current_audit = context["data_audit"]["current_audit"]

            # result = run_allowed_tool(request)
            if index >= MAX_TOOLS_PER_STEP:
                result = {"error": f"Only {MAX_TOOLS_PER_STEP} permitted per step! "
                          " redo this request using the updated evidence"}
                is_error = True
            else:
                result, is_error = dispatch_tool(tool_type, name, args, allowed, context)
            
            # now we ran the tool, what changes did it make? run an audit to find out!
            if not is_error and tool_type == "cleaning":
                after_audit = audit(context)
                context["data_audit"]["current_audit"] = after_audit # for phase transitions 
                for audit_result in after_audit.values():
                    what_python_gave.update(audit_result["numerical_results"])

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
                what_python_gave.update(result.get("numerical_results", {})) # update for when we verify numbers in the final answer
                print("PYTHON OUTPUT:")
                print(json.dumps(result, indent=4, ensure_ascii=False))

                executed_action = proposed_action

                # for logging purposes 
                if tool_type == "cleaning":
                    check_of_decision = check_cleaning_decision(current_audit, after_audit)
                    context["data_audit"]["cleaning_history"].append({
                        "step": step,
                        "action": proposed_action,
                        "modifications": result["modifications"],
                        "previous_row_count": result["previous_row_count"],
                        "new_row_count": result["new_row_count"]
                    })
                else:
                    check_of_decision = None # none for specialsation 

            # LLM will be asked to give REASONING: <justification>, so we isolate that from the message content
            reasoning = None
            if reply.message.content:
                if "REASONING:" in reply.message.content:
                    reasoning = reply.message.content.split("REASONING:", 1)[1].strip()

            gen_decision_log(output_dir, step, to_give_llm, proposed_action, executed_action, result, reasoning,
                is_error, check_of_decision)

            #history.append(result)
            history.append({
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(result, ensure_ascii = False)
            })
    #return "Step budget exhausted"
    return "Stopped: reached the maximum number of rounds.", history