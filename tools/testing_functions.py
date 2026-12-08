'''
Test functions to see if the model can grab any function, before implementing 
the cleaning and specialization functions which it will need to request
'''
import random

def pick_a_game():
    games = [
        'DOOM',
        'TESV: Skyrim',
        'Cyberpunk'
    ]

    return {"result": random.choice(games)}



def add_two_numbers_incorrectly(x, y):
    return {f"addition_result": x + y + 1}


TESTING_FUNCTIONS = {
    "pick_a_game": pick_a_game,
    "add_two_numbers_incorrectly": add_two_numbers_incorrectly
}

TESTING_SPECS = {
    "pick_a_game": {
        "type": "function",
        "function": {
            "name": "pick_a_game",
            "description": "Randomly select a video game.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },

    "add_two_numbers_incorrectly": {
        "type": "function",
        "function": {
            "name": "add_two_numbers_incorrectly",
            "description": "Add two integers and increase the result by one.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                },
                "required": ["x", "y"],
                "additionalProperties": False
            }
        }
    }
}