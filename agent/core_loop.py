import json 
import os
import ollama
import httpx
from agent.verification import check_cleaning_decision, numerical_verification, check_specialisation_decision
from tools.specialisation_functions import specialisation_complete, eda
from agent.communication import (setup_response, CLEANING_PHASE_OVER,SPECIALISATION_PHASE_OVER, cleaning_messages, specialisation_messages, summary_messages)
from agent.tool_manager import get_all_tools, dispatch_tool, get_tool_type, TOOLS, tool_call_is_text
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
# having multiple tools per step may introduce some issues with stale decisions
MAX_TOOLS_PER_STEP = 1 # currently experimenting with 1 to see if we will reach the req limit
MAX_CLEANING_STEPS = 8
MAX_SPECIALISATION_STEPS = 3 

def run_agent(task, system, config, client, options, output_dir, context, history=None):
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

    previous_error = None # what did the llm try but have rejected? 

    what_python_gave = {}
    for audit_result in clean_slate_audit.values():
        what_python_gave.update(audit_result["numerical_results"]) # for number verification
    #for step in range(MAX_STEPS):
    for step in range(1, MAX_STEPS +1):

        # do we need to change phase ?
        if current_phase == "cleaning":
            do_any_remain, limitations = problems_remain(context["data_audit"]["current_audit"])

            # cleaning is done if it is assumed to be done cleaning or if max cleaning steps reached
            if do_any_remain == False or step > MAX_CLEANING_STEPS:
                current_phase = "specialisation"
                context["data_audit"]["limitations"] = limitations

                # now in specialisation, so we take what the eda gives 
                eda_result = eda(context)
                context["specialisation"]["eda_statistics"] = eda_result["eda_statistics"]
                what_python_gave.update(eda_result["numerical_results"])
                previous_error = None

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
            # is the tool were trying to get one which can solve our detected problems? 
            tools = [
                tool for tool in tools
                if tool["function"]["name"].replace("clean_", "audit_", 1)
                in compact_audit(context["data_audit"]["current_audit"])
            ]

            # is the tool were trying to get the one which just failed? 
            if isinstance(previous_error, dict) and len(tools) > 1:
                tools = [tool for tool in tools
                    if tool["function"]["name"] != previous_error["tool"]
                ]

            to_give_llm = cleaning_messages(system, context, previous_error)

        elif current_phase == "specialisation":
            completed_plots = []

            for entry in context["specialisation"]["specialisation_history"]:
                completed_plots.append(entry["action"]["name"])

            tools = [tool for tool in tools
                if tool["function"]["name"] not in completed_plots] # prevent the same plot from being plotted 
            to_give_llm = specialisation_messages(system, context, previous_error, completed_plots)

        elif current_phase == "summary":

            what_python_gave["before_row_count"] = context["original_row_count"]
            what_python_gave["after_row_count"] = len(context["data"])

            to_give_llm = summary_messages(system, context)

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
            return final_answer

        # if not reply.requests_tool:
        if not reply.message.tool_calls:
            # return "Stopped for another reason" (in this case, no tool was called)
            print("WARNING: Model did not call a tool.")
            gen_llm_trace(output_dir, "missing_tool_call", step,model_id=reply.model,error="Model returned no tool call.")

            history.append({
                "role": "user",
                "content": ("A tool call is required in this phase. "
                    "Choose ONLY ONE available tool based on the audit.")
            })
            previous_error = "No tool was called. Select exactly one available tool."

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
                result = {"error": f"Only {MAX_TOOLS_PER_STEP} permitted per step! redo this request using the updated evidence"}
                is_error = True

            elif name not in [tool["function"]["name"] for tool in tools]: # suggestion for this from chatGPT
                result = {"error": "Tool is not currently available."}
                is_error = True

            else:
                result, is_error = dispatch_tool(tool_type, name, args, allowed, context)

            # start storing feedback for the next request 
            if index == 0:
                if is_error:
                    previous_error = {
                        "tool": name,
                        "arguments": args,
                        "error": result
                    }
                elif len(reply.message.tool_calls) > 1:
                    previous_error = "Only one tool call is permitted per response."
                else:
                    previous_error = None # clear feedback, it was successfull 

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
            
            # LLM will be asked to give REASONING: <justification>, so we isolate that from the message content
            reasoning = None
            if reply.message.content:
                if "REASONING:" in reply.message.content:
                    reasoning = reply.message.content.split("REASONING:", 1)[1].strip()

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

                elif tool_type == "specialisation":

                    variable = ""

                    if reasoning and "|" in reasoning:
                        variable = reasoning.split("|", 1)[0].strip()

                    check_of_decision = check_specialisation_decision(context, name, variable)

                    context["specialisation"]["specialisation_history"].append({
                        "step": step,
                        "action": proposed_action,
                        "plot_path": result["plot_path"],
                        "numerical_results": result["numerical_results"],
                        "reasoning": reasoning,
                        "check_of_decision": check_of_decision
                    })


            gen_decision_log(output_dir, step, to_give_llm, proposed_action, executed_action, result, reasoning,
                is_error, check_of_decision)

            #history.append(result)
            history.append({
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(result, ensure_ascii = False)
            })
    #return "Step budget exhausted"
    return "Stopped: reached the maximum number of rounds."